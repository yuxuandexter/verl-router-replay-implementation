import os
import argparse
import hydra
import copy
import torch
import torch.nn as nn
import torch.distributed as dist

from transformers import AutoConfig
from omegaconf import OmegaConf

from verl.utils.torch_dtypes import PrecisionType
from verl.utils.model import load_mcore_dist_weights, update_model_config, load_verl_model_weights
from verl.workers.megatron_workers import set_random_seed
from verl.models.mcore import hf_to_megatron_args, get_mcore_forward_fn
from verl.utils.megatron_utils import get_model, init_megatron_optim_config, init_model_parallel_config
from verl.utils.megatron.tensor_parallel import vocab_parallel_log_probs_from_logits, vocab_parallel_entropy
from verl.models.mcore.util import build_packed_seq_params_with_seq_idx
from verl.utils.megatron import sequence_parallel as sp_utils
from verl.utils.megatron.optimizer import get_megatron_optimizer

from megatron.training.training import get_optimizer_param_scheduler
from megatron.core import parallel_state as mpu
from megatron.training.global_vars import set_args, get_args
from megatron.training.arguments import core_transformer_config_from_args, validate_args

from tests.gptmodel.utils import unpad_input, pad_input
from tests.gptmodel.test_gptmodel_forward import (
    build_mcore_model,
    forward_and_save_mcore_model,
    initialize_distributed,
    gen_input
)

parser = argparse.ArgumentParser()
parser.add_argument('--model', choices=['turbopp-tp4ep8'], default='turbopp-tp4ep8', type=str)
parser.add_argument('--save-dir', type=str, default='/cpfs02/user/baodong.lh/test_dir/gptmodel/logits')


"""
Prepare reuse_selected_experts for Verl Model
"""

def build_verl_model(model_path, hydra_config, hf_config):
    from verl.workers.megatron_workers import set_random_seed
    set_random_seed(42)
    megatron_config = OmegaConf.create({
        'sequence_parallel': True,
        'param_dtype': PrecisionType.to_str(torch.bfloat16),
        'tensor_model_parallel_size': mpu.get_tensor_model_parallel_world_size(),
        'expert_model_parallel_size': mpu.get_expert_model_parallel_world_size(),
        'pipeline_model_parallel_rank': mpu.get_pipeline_model_parallel_rank(),
        'pipeline_model_parallel_size': mpu.get_pipeline_model_parallel_world_size(),
        'virtual_pipeline_model_parallel_rank': mpu.get_virtual_pipeline_model_parallel_rank(),
        'virtual_pipeline_model_parallel_size': mpu.get_virtual_pipeline_model_parallel_world_size(),
    })
    megatron_config = init_model_parallel_config(megatron_config)
    megatron_config.enable_gradient_checkpointing = False
    setattr(megatron_config, 'calculate_per_token_loss', hydra_config.actor_rollout_ref.actor.get('use_true_token_loss', False))

    def _provider(pre_process, post_process):
        from verl.utils.model import get_parallel_model_from_config
        model = get_parallel_model_from_config(
            config=hf_config,
            megatron_config=megatron_config, # 此处应补齐实际并行配置
            pre_process=pre_process,
            post_process=post_process,
            share_embeddings_and_output_weights=getattr(hf_config, "tie_word_embeddings", False),
            value=False)
        model = model.eval()
        return model

    actor_module = get_model(_provider, wrap_with_ddp=True, use_distributed_optimizer=True)

    config = OmegaConf.create({
        'model': {
            'path': model_path
        }
    })

    hf_config = load_verl_model_weights(
        config,
        hf_config,
        actor_module,
    )

    return actor_module, hf_config, megatron_config


def forward_verl_model(verl_model, input_ids, attention_mask, batch_size, seq_len):
    input_id_rmpad_for_verlmodel, indices, cu_seqlens, maxlen, _ = unpad_input(input_ids.unsqueeze(dim=-1), attention_mask)
    label_rmpad = torch.roll(input_id_rmpad_for_verlmodel, shifts=-1, dims=0)

    with torch.no_grad():
        verl_output = verl_model(
            input_id_rmpad_for_verlmodel,
            indices=indices,
            cu_seqlens=cu_seqlens,
            max_seqlen_in_batch=maxlen,
            past_selected_experts=None,
            batch_size=batch_size,
            sequence_length=seq_len,
            output_selected_experts=True,
        )
    verl_logits = verl_output['logits']

    with torch.no_grad():
        # NOTE(gh): workaround to avoid inplaced logits error when call backward
        entropy = vocab_parallel_entropy(verl_logits) # (total_nnz, 1)
    log_probs = vocab_parallel_log_probs_from_logits(verl_logits, label_rmpad) # (total_nnz, 1)

    output_dict = {
        'entropy': entropy,
        'log_probs': log_probs,
        'logits': verl_logits.squeeze(dim=2)
    }

    output_dict = {
        k: pad_input(hidden_states=v, indices=indices, batch=batch_size, seqlen=seq_len).squeeze(-1)
        for k, v in output_dict.items()
    }

    return output_dict


TEST_MODEL = {
    'turbopp-tp4ep8': {
        "verl_ckpt_path": "/cpfs02/user/baodong.lh/checkpoints/verl/qwen3-turbo-hf2verl/actor",
        "hf_path": "/cpfs02/user/baodong.lh/checkpoints/huggingface/qwen3-turbo-hf2verl-tp2ep8",
        "tokenizer_path": "/cpfs02/user/baodong.lh/checkpoints/tokenizer/qwen2_tokenizer_empty_system_force_thinking",
        "tp_size": 4,
        "ep_size": 8,
        "pp_size": 1,
    },
}


def prepare_verl_reuse_selected_experts(
    args, hydra_config, test_model, verl_ckpt_path, hf_path, tokenizer_path, tp_size, ep_size, pp_size, vpp=None
):
    save_dir = args.save_dir
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    initialize_distributed(tp_size, ep_size, pp_size, vpp=None)
    
    hf_config = AutoConfig.from_pretrained(hf_path)
    ## FIRST: GET VERL BASELINE
    verl_model = build_verl_model(verl_ckpt_path, hydra_config, hf_config)
    input_ids, attention_mask, position_ids, batch_size, seq_len = gen_input(tokenizer)
    verl_output = forward_verl_model(verl_model[0][0], input_ids, attention_mask, batch_size, seq_len)
    selected_experts_output = verl_model[0][0].module.module.selected_experts_output
    verl_selected_experts = selected_experts_output.selected_experts
    if len(verl_selected_experts) > 1:
        verl_selected_experts = torch.cat(verl_selected_experts, dim=0)
    else:
        verl_selected_experts = verl_selected_experts[0]
    
    # SAVE VERL OUTPUT AND SELECTED EXPERTS 
    verl_save_dir = os.path.join(save_dir, test_model, f'reuse_selected_experts_output/verl')
    os.makedirs(verl_save_dir, exist_ok=True)
    output_save_path = os.path.join(verl_save_dir, f'output_{torch.distributed.get_rank()}.pt')
    torch.save(verl_output, output_save_path)
    selected_experts_save_path = os.path.join(verl_save_dir, f'selected_experts_{torch.distributed.get_rank()}.pt')
    torch.save(verl_selected_experts, selected_experts_save_path)

    return


@hydra.main(config_path='../../../verl/trainer/config', config_name='ppo_megatron_trainer.yaml', version_base=None)
def prepare_verl_reuse_selected_experts_hydra(hydra_config):
    args = parser.parse_args()
    test_model = args.model
    kwargs = TEST_MODEL[test_model]
    prepare_verl_reuse_selected_experts(args, hydra_config, test_model, **kwargs)


if __name__ == '__main__':
    prepare_verl_reuse_selected_experts_hydra()