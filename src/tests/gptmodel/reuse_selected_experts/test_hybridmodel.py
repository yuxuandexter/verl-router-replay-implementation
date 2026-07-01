import os
import argparse
import hydra
import torch

from transformers import AutoConfig

from tests.gptmodel.test_gptmodel_forward import (
    build_mcore_model,
    initialize_distributed,
    destroy_distributed,
)
from tests.gptmodel.reuse_selected_experts.utils import (
    build_optimizer_and_lr_scheduler,
    check_consistency,
    get_output_and_selected_experts,
)

# # !/bin/bash
# set -exo pipefail

# export ROOT=/cpfs01/user/baodong.lh/hybrid
# export QWEN3_PATH=${ROOT}/verl/Qwen3 # change to Megatron-LM if test verl model
# export VERL_PATH=${ROOT}/verl
# export UNIFORM_EVAL_ROOT=${VERL_PATH}/uniform-eval
# EVAL_PATH=$UNIFORM_EVAL_ROOT/src

# export FLASH_MOE_SWIGLU_USE_SILU_ON_A=1


# export UNIFORM_EVAL_NO_BAN_MODULES=1
# export UNIFORM_EVAL_PREPROCESS=dpsk

# export EVAL_SERVER_URL=${EVAL_SERVER_URL:-"http://code-task-code-task-temaabbomm.cn-hangzhou.fcapp.run"}

# export CUDA_DEVICE_MAX_CONNECTIONS=1

# export NVTE_FUSED_ATTN=0
# export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0

# cd ${VERL_PATH}

# SAVE_DIR=${ROOT}/test_dir/gptmodel/logits
# TEST_MODEL='turbopp-hybrid-tp4ep8'

# mkdir -p ${SAVE_DIR}
# mkdir -p ut/reuse_selected_experts/

# export PYTHONPATH=$VERL_PATH:$QWEN3_PATH:$EVAL_PATH:$PYTHONPATH
# torchrun --nproc_per_node=8 tests/gptmodel/reuse_selected_experts/test_hybridmodel_reuse_selected_experts.py 2>&1 | tee ut/reuse_selected_experts/hybridmodel.log

parser = argparse.ArgumentParser()
parser.add_argument('--model', choices=['turbopp-hybrid-tp4ep8'], default='turbopp-hybrid-tp4ep8', type=str)
parser.add_argument('--save-dir', type=str, default='/cpfs01/user/baodong.lh/coderl_dev/test_dir/hybridmodel/logits')

TEST_MODEL = {
    'turbopp-hybrid-tp4ep8': {
        "dist_ckpt_path": "/cpfs01/data/shared/Group-m6/jingyuheng.jyh/hf-ckpts/qwen3-model-sft-QWen3-Turbo-HybridB-bf16-mp4-pp1-ep2-cp1-lr-7e-6-minlr-7e-7-mbs-1-bs-384-seqlen-65536-mlc-0.0-top6-cf-0-tokenizer-hf_tokenizer_replace_eos/iter_0002161",
        "hf_path": "/cpfs01/data/shared/Group-m6/jingyuheng.jyh/hf-ckpts/qwen3-model-sft-QWen3-Turbo-HybridB-bf16-mp4-pp1-ep2-cp1-lr-7e-6-minlr-7e-7-mbs-1-bs-384-seqlen-65536-mlc-0.0-top6-cf-0-tokenizer-hf_tokenizer_replace_eos-hf-step2161",
        "tokenizer_path": "/cpfs01/data/shared/Group-m6/jingyuheng.jyh/tokenizer/qwen2_tokenizer_empty_system_force_thinking",
        "tp_size": 4,
        "ep_size": 8,
        "pp_size": 1,
    },
}


def test_hybridmodel_reuse_selected_experts(
    args, hydra_config, test_model, dist_ckpt_path, hf_path, tokenizer_path, tp_size, ep_size, pp_size, vpp=None
):
    save_dir = args.save_dir
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    initialize_distributed(tp_size, ep_size, pp_size, vpp=None)
    
    hf_config = AutoConfig.from_pretrained(hf_path)

    mcore_model = build_mcore_model(dist_ckpt_path, hf_config, tokenizer, hydra_config)

    hydra_config.actor_rollout_ref.actor.optim.total_training_steps = 100
    hydra_config.actor_rollout_ref.actor.optim.start_weight_decay = 0.01
    hydra_config.actor_rollout_ref.actor.optim.end_weight_decay = 0.01 
    optimizer, lr_scheduler = build_optimizer_and_lr_scheduler(hydra_config, mcore_model)

    # Get hybridmodel results
    def register_moe_route_hooks(model: torch.nn.Module):
        from megatron.core.transformer.moe.flashmoe_router import FlashMoETopKRouter, capture_route_hook
        handles = []
        for m in model.modules():
            if isinstance(m, FlashMoETopKRouter):
                h = m.register_forward_hook(capture_route_hook)
                handles.append(h)
        return handles

    def remove_hooks(handles):
        for h in handles:
            h.remove()

    handles = register_moe_route_hooks(mcore_model[0])
    hybridmodel_output, hybridmodel_selected_experts = get_output_and_selected_experts(
        args, test_model, mcore_model, hf_config, tokenizer, 1, output_selected_experts=True
    )
    remove_hooks(handles)

    loss = hybridmodel_output['log_probs'].mean()
    torch.autograd.backward(loss, grad_tensors=None)
    is_success, grad_norm, _ = optimizer.step()
    torch.save(grad_norm, f"{save_dir}/{test_model}/reuse_selected_experts_output/gptmodel_step_1_cp_1/grad_norm_{torch.distributed.get_rank()}.pt")
    lr_scheduler.step(increment=1)
    optimizer.zero_grad()

    hybridmodel_output_round2, hybridmodel_selected_experts_round2 = get_output_and_selected_experts(
        args, test_model, mcore_model, hf_config, tokenizer, 2, past_selected_experts=hybridmodel_selected_experts, output_selected_experts=True
    )

    check_consistency(hybridmodel_selected_experts, hybridmodel_selected_experts_round2, name="hybridmodel_reuse_selected_experts")

    loss = hybridmodel_output_round2['log_probs'].mean()
    torch.autograd.backward(loss, grad_tensors=None)
    is_success, grad_norm, _ = optimizer.step()
    torch.save(grad_norm, f"{save_dir}/{test_model}/reuse_selected_experts_output/gptmodel_step_2_cp_1/grad_norm_{torch.distributed.get_rank()}.pt")
    lr_scheduler.step(increment=1)
    optimizer.zero_grad()

    del mcore_model
    del optimizer
    del lr_scheduler
    destroy_distributed()


@hydra.main(config_path='../../../verl/trainer/config', config_name='ppo_megatron_trainer.yaml', version_base=None)
def test_hybridmodel_reuse_selected_experts_hydra(hydra_config):
    test_model = args.model
    kwargs = TEST_MODEL[test_model]
    test_hybridmodel_reuse_selected_experts(args, hydra_config, test_model, **kwargs)


if __name__ == '__main__':
    args = parser.parse_args()
    test_hybridmodel_reuse_selected_experts_hydra()
    print("TEST PASSED!")