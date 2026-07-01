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
    check_non_zeros,
    get_output_and_selected_experts,
    load_output_and_selected_experts,
)

parser = argparse.ArgumentParser()
parser.add_argument('--model', choices=['turbopp-tp4ep8'], default='turbopp-tp4ep8', type=str)
parser.add_argument('--save-dir', type=str, default='/cpfs02/user/baodong.lh/test_dir/gptmodel/logits')

# # !/bin/bash
# set -exo pipefail

# export ROOT=/home/data/baodong.lh/text
# export MEGATRON_LM_PATH=${ROOT}/Megatron-LM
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

# SAVE_DIR=/cpfs02/user/baodong.lh/test_dir/gptmodel/logits
# TEST_MODEL='turbopp-tp4ep8'

# ORIGIN_PYTHON_PATH=${PYTHONPATH}
# mkdir -p ut/reuse_selected_experts/

# if [[ ! -d ${SAVE_DIR}/${TEST_MODEL}/reuse_selected_experts_output/verl ]]; then
#     export PYTHONPATH=$VERL_PATH:$MEGATRON_LM_PATH:$EVAL_PATH:$ORIGIN_PYTHON_PATH
#     torchrun --nproc_per_node=8 tests/gptmodel/reuse_selected_experts/prepare_verl.py 2>&1 | tee ut/reuse_selected_experts/verl.log
# else
#     echo "SKIP prepare_verl.py"
# fi

# if [[ ! -d ${SAVE_DIR}/${TEST_MODEL}/reuse_selected_experts_output/gptmodel_step_1_cp_1 ]]; then
#     export PYTHONPATH=$VERL_PATH:$QWEN3_PATH:$EVAL_PATH:$ORIGIN_PYTHON_PATH
#     torchrun --nproc_per_node=8 tests/gptmodel/reuse_selected_experts/test_gptmodel.py 2>&1 | tee ut/reuse_selected_experts/gptmodel.log
# else
#     echo "SKIP test_gptmodel.py"
# fi

# export PYTHONPATH=$VERL_PATH:$QWEN3_PATH:$EVAL_PATH:$ORIGIN_PYTHON_PATH
# torchrun --nproc_per_node=8 tests/gptmodel/reuse_selected_experts/test_gptmodel_with_cp.py 2>&1 | tee ut/reuse_selected_experts/gptmodel_with_cp.log

"""
Testing reuse_selected_experts for GPTModel
"""


TEST_MODEL = {
    'turbopp-tp4ep8': {
        "dist_ckpt_path": "/cpfs02/user/baodong.lh/checkpoints/dist_ckpt/qwen3-turbo-hf2verl-tp2ep8",
        "hf_path": "/cpfs02/user/baodong.lh/checkpoints/huggingface/qwen3-turbo-hf2verl-tp2ep8",
        "tokenizer_path": "/cpfs02/user/baodong.lh/checkpoints/tokenizer/qwen2_tokenizer_empty_system_force_thinking",
        "tp_size": 4,
        "ep_size": 8,
        "pp_size": 1,
        "cp_size": 2,
    },
}

def test_gptmodel_reuse_selected_experts_with_cp(
    args, hydra_config, test_model, dist_ckpt_path, hf_path, tokenizer_path, tp_size, ep_size, pp_size, cp_size, vpp=None
):
    save_dir = args.save_dir
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    initialize_distributed(tp_size, ep_size, pp_size, cp_size, vpp=None)
    
    hf_config = AutoConfig.from_pretrained(hf_path)

    mcore_model = build_mcore_model(dist_ckpt_path, hf_config, tokenizer, hydra_config)

    hydra_config.actor_rollout_ref.actor.optim.total_training_steps = 100
    hydra_config.actor_rollout_ref.actor.optim.start_weight_decay = 0.01
    hydra_config.actor_rollout_ref.actor.optim.end_weight_decay = 0.01 
    optimizer, lr_scheduler = build_optimizer_and_lr_scheduler(hydra_config, mcore_model)

    gptmodel_save_dir = os.path.join(save_dir, test_model, f'reuse_selected_experts_output/gptmodel_step_1_cp_1')

    if os.path.exists(gptmodel_save_dir):
        gptmodel_output, gptmodel_selected_experts = load_output_and_selected_experts(gptmodel_save_dir)
    else:
        raise RuntimeError("Please run function test_gptmodel first!")

    # Get gptmodel results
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
    gptmodel_cp_output, gptmodel_cp_selected_experts = get_output_and_selected_experts(
        args, test_model, mcore_model, hf_config, tokenizer, 1, cp_size=cp_size, output_selected_experts=True
    )
    remove_hooks(handles)

    check_consistency(gptmodel_selected_experts, gptmodel_cp_selected_experts, name="gptmodel_cp_reuse_selected_experts")

    loss = gptmodel_cp_output['log_probs'].mean() * 100
    torch.autograd.backward(loss, grad_tensors=None)
    optimizer.step()
    lr_scheduler.step(increment=1)
    optimizer.zero_grad()

    gptmodel_cp_output_round2, gptmodel_cp_selected_experts_round2 = get_output_and_selected_experts(
        args, test_model, mcore_model, hf_config, tokenizer, 2, cp_size=cp_size, past_selected_experts=gptmodel_selected_experts, output_selected_experts=True
    )

    check_consistency(gptmodel_cp_selected_experts, gptmodel_cp_selected_experts_round2, name="gptmodel_cp_reuse_selected_experts")

    del mcore_model
    del optimizer
    del lr_scheduler
    destroy_distributed()



@hydra.main(config_path='../../../verl/trainer/config', config_name='ppo_megatron_trainer.yaml', version_base=None)
def test_gptmodel_reuse_selected_experts_hydra(hydra_config):
    args = parser.parse_args()
    test_model = args.model
    kwargs = TEST_MODEL[test_model]
    test_gptmodel_reuse_selected_experts_with_cp(args, hydra_config, test_model, **kwargs)


if __name__ == '__main__':
    test_gptmodel_reuse_selected_experts_hydra()
    print("TEST PASSED!")