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

# export ROOT=/cpfs02/user/shentuchenyang.s/workspace/dev_vl/20251103
# export QWEN3_PATH=${ROOT}/Qwen3 # change to Megatron-LM if test verl model
# export VERL_PATH=${ROOT}/verl
# export UNIFORM_EVAL_ROOT=${VERL_PATH}/uniform-eval
# EVAL_PATH=$UNIFORM_EVAL_ROOT/src

# # UPDATE
# pip install oss2 mathruler
# pip install --force-reinstall --no-deps https://ofasys-multimodal-wlcb-3-toshanghai.oss-accelerate.aliyuncs.com/wpf272043/keepme/qwen_vl_utils-0.0.12-py3-none-any.whl
# export NCCL_SOCKET_IFNAME=eth0
# export GLOO_SOCKET_IFNAME=eth0
# export NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=eth0

# export FLASH_MOE_SWIGLU_USE_SILU_ON_A=1


# export UNIFORM_EVAL_NO_BAN_MODULES=1
# export UNIFORM_EVAL_PREPROCESS=dpsk

# export EVAL_SERVER_URL=${EVAL_SERVER_URL:-"http://code-task-code-task-temaabbomm.cn-hangzhou.fcapp.run"}

# export CUDA_DEVICE_MAX_CONNECTIONS=1

# export NVTE_FUSED_ATTN=0
# export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0

# cd ${VERL_PATH}

# SAVE_DIR=${ROOT}/tmp

# mkdir -p ${SAVE_DIR}

# export PYTHONPATH=$VERL_PATH:$QWEN3_PATH:$EVAL_PATH:$PYTHONPATH
# torchrun --nproc_per_node=8 tests/gptmodel/reuse_selected_experts/test_vl_model.py 2>&1 | tee ${ROOT}/ut_vl_selected_experts.log

parser = argparse.ArgumentParser()
parser.add_argument('--model', choices=['vl-23B'], default='vl-23B', type=str)
parser.add_argument('--save-dir', type=str, default='/cpfs02/user/shentuchenyang.s/workspace/dev_vl/20251103/tmp')

TEST_MODEL = {
    'vl-23B': {
        "dist_ckpt_path": "/cpfs02/shared/Group-m6/wpf272043/checkpoint_sync/qwen3vl-moe-23a2-instruct/mcore/iter_0000193",
        "hf_path": "/cpfs02/shared/Group-m6/wpf272043/checkpoint_sync/qwen3vl-moe-23a2-instruct/opensource/iter_0000193",
        "tokenizer_path": "/cpfs02/shared/Group-m6/wpf272043/checkpoint_sync/qwen3vl-moe-23a2-instruct/opensource/iter_0000193",
        "tp_size": 2,
        "ep_size": 8,
        "pp_size": 1,
    },
}


def test_vl_model_reuse_selected_experts(
    args, hydra_config, test_model, dist_ckpt_path, hf_path, tokenizer_path, tp_size, ep_size, pp_size, vpp=None
):
    save_dir = args.save_dir
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    initialize_distributed(tp_size, ep_size, pp_size, vpp=None)
    
    hf_config = AutoConfig.from_pretrained(hf_path)

    hydra_config.actor_rollout_ref.model.is_visual_model=True
    mcore_model = build_mcore_model(dist_ckpt_path, hf_config, tokenizer, hydra_config)

    hydra_config.actor_rollout_ref.actor.optim.total_training_steps = 100
    hydra_config.actor_rollout_ref.actor.optim.start_weight_decay = 0.01
    hydra_config.actor_rollout_ref.actor.optim.end_weight_decay = 0.01 
    optimizer, lr_scheduler = build_optimizer_and_lr_scheduler(hydra_config, mcore_model)

    # Get vl model results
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
    vl_model_output, vl_model_selected_experts = get_output_and_selected_experts(
        args, test_model, mcore_model, hf_config, tokenizer, 1, output_selected_experts=True
    )
    remove_hooks(handles)

    loss = vl_model_output['log_probs'].mean()
    torch.autograd.backward(loss, grad_tensors=None)
    is_success, grad_norm, _ = optimizer.step()
    torch.save(grad_norm, f"{save_dir}/{test_model}/reuse_selected_experts_output/gptmodel_step_1_cp_1/grad_norm_{torch.distributed.get_rank()}.pt")
    lr_scheduler.step(increment=1)
    optimizer.zero_grad()

    vl_model_output_round2, vl_model_selected_experts_round2 = get_output_and_selected_experts(
        args, test_model, mcore_model, hf_config, tokenizer, 2, past_selected_experts=vl_model_selected_experts, output_selected_experts=True
    )

    check_consistency(vl_model_selected_experts, vl_model_selected_experts_round2, name="vl_model_reuse_selected_experts")

    loss = vl_model_output_round2['log_probs'].mean()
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
def test_vl_model_reuse_selected_experts_hydra(hydra_config):
    test_model = args.model
    kwargs = TEST_MODEL[test_model]
    test_vl_model_reuse_selected_experts(args, hydra_config, test_model, **kwargs)


if __name__ == '__main__':
    args = parser.parse_args()
    test_vl_model_reuse_selected_experts_hydra()
    print("TEST PASSED!")