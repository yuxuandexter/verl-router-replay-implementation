# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The main entry point to run the PPO algorithm
"""

import os
import gc
import logging
import sys
import time
import concurrent.futures
from importlib.metadata import version
from packaging import version as vs

import ray
import torch
import torch.distributed
import torch.nn as nn
from omegaconf import DictConfig

from verl.single_controller.base.megatron.worker import MegatronWorker
from verl.workers.actor.megatron_actor import MegatronPPOActor
from verl.workers.critic.megatron_critic import MegatronPPOCritic
from verl.workers.reward_model.megatron.reward_model import MegatronRewardModel

from verl.single_controller.base.decorator import register, Dispatch
from verl import DataProto
from verl.utils.fs import copy_to_local
from verl.utils.debug import log_gpu_memory_usage, log_rank0
from verl.utils.model import load_megatron_model_weights, load_megatron_gptmodel_weights, load_mcore_dist_weights, load_verl_model_weights, is_fp8_rollout
from verl.utils.flops_counter import FlopsCounter
from verl.utils.dataset.preprocess_utils import batch_process_data
from verl.utils.ray_utils import parallel_put, parallel_get

from verl.utils.checkpoint.megatron_checkpoint_manager import MegatronCheckpointManager
from verl.utils.megatron_utils import (
    init_model_parallel_config,
    load_megatron_model_to_gpu,
    load_megatron_optimizer,
    load_megatron_param_and_grad,
    offload_megatron_model_to_cpu,
    offload_megatron_optimizer,
    offload_megatron_param_and_grad,
    MegatronTrainerMemoryManager,
    warmup_megatron_communication,
    warmup_linear_attention_triton_kernels,
    clear_global_variables,
)

from verl.utils import hf_tokenizer, hf_processor
from codetiming import Timer

from megatron.core import parallel_state as mpu
from megatron.core import ModelParallelConfig

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv('VERL_PPO_LOGGING_LEVEL', 'WARN'))


# TODO: align random seed with fsdp
def set_random_seed(seed):
    import torch
    import numpy as np
    import random
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.device_count() > 0:
        from megatron.core import tensor_parallel
        tensor_parallel.model_parallel_cuda_manual_seed(seed)
    # FIXME: torch cumsum not support deterministic (used in vllm sampler),
    # https://github.com/pytorch/pytorch/issues/89492
    # torch.use_deterministic_algorithms(True, warn_only=True)
    # os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


class ActorRolloutRefWorker(MegatronWorker):
    """
    This worker can be instantiated as a standalone actor or a standalone rollout or a standalone reference policy
    or a hybrid engine based on the config.rollout
    """

    def __init__(self, config: DictConfig, role: str):
        super().__init__()
        self.config = config

        # NOTE(sgm): We utilize colocate WorkerGroup by default.
        # As a result, Workers for different model share the same process.
        # Therefore, we only require one distribute initialization.
        # To utilize different parallel startegy in different models:
        # 1, users should disable WorkerDict; 2.assign different ResourcePool to different models,
        # 3. and apply the following patch in ray==2.10, https://github.com/ray-project/ray/pull/44385
        if not torch.distributed.is_initialized():
            rank = int(os.environ['LOCAL_RANK'])
            from datetime import timedelta
            torch.distributed.init_process_group(backend="cpu:gloo,cuda:nccl", timeout=timedelta(minutes=self.config.distributed_timeout_minutes))
            torch.cuda.set_device(rank)

            if self.config.actor.megatron.sequence_parallel:
                os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
            mpu.initialize_model_parallel(
                tensor_model_parallel_size=self.config.actor.megatron.tensor_model_parallel_size,
                pipeline_model_parallel_size=self.config.actor.megatron.pipeline_model_parallel_size,
                virtual_pipeline_model_parallel_size=self.config.actor.megatron.virtual_pipeline_model_parallel_size,
                expert_model_parallel_size=self.config.actor.megatron.expert_model_parallel_size,
                expert_tensor_parallel_size=1, # we should set this to 1 for enabling flashmoe's hyper expert parallel
                pipeline_model_parallel_split_rank=None,
                use_sharp=False,
                context_parallel_size=self.config.actor.megatron.context_parallel_size,
                nccl_communicator_config_path=None,
            )

        set_random_seed(seed=self.config.actor.megatron.seed)

        self.role = role
        assert self.role in ['actor', 'rollout', 'ref', 'actor_rollout', 'actor_rollout_ref']

        self._is_actor = self.role in ['actor', 'actor_rollout', 'actor_rollout_ref']
        self._is_rollout = self.role in ['rollout', 'actor_rollout', 'actor_rollout_ref']
        self._is_ref = self.role in ['ref', 'actor_rollout_ref']

        # TODO(sgm): Currently, we only support reference model param offload
        # will support other offload later
        self._is_offload_param = False
        self._is_offload_grad = False
        self._is_offload_optimizer = False

        assert self.config.model.load_from in ('dist_ckpt', 'verl', 'huggingface'), "Only Support load from dist_ckpt / verl / huggingface."

        self.use_gptmodel = self.config.model.use_gptmodel
        self.is_omni_model = self.config.model.is_omni_model
        self.is_visual_model = self.config.model.is_visual_model
        self.enable_get_args = self.config.model.enable_get_args

        if not self.use_gptmodel:
            logger.warning('Verl Model will be deprecated in future and use GPTModel instead.')


        if self.use_gptmodel:
            assert self.config.model.load_from in ('dist_ckpt', 'huggingface'), "GPTModel only support load from dist_ckpt / huggingface checkpoin."
        else:
            assert self.config.model.load_from in ('verl', 'huggingface'), "Verl Model only support load from verl / huggingface checkpoint."

        # normalize config
        if self._is_actor and self._is_rollout:
            self.config.actor.ppo_mini_batch_size *= self.config.rollout.n
            self.config.actor.ppo_mini_batch_size //= mpu.get_data_parallel_world_size()
            if self.config.actor.get('ppo_micro_batch_size', None):
                self.config.actor.ppo_micro_batch_size //= mpu.get_data_parallel_world_size()
                self.config.rollout.log_prob_micro_batch_size //= mpu.get_data_parallel_world_size()
                self.config.actor.ppo_micro_batch_size_per_gpu = self.config.actor.ppo_micro_batch_size
                self.config.rollout.log_prob_micro_batch_size_per_gpu = self.config.rollout.log_prob_micro_batch_size

            self._is_offload_param = self.config.actor.megatron.get('param_offload', False)
            self._is_offload_grad = self.config.actor.megatron.get('grad_offload', False)
            self._is_offload_optimizer = self.config.actor.megatron.get('optimizer_offload', False)
            self._is_offload = self._is_offload_param or self._is_offload_grad or self._is_offload_optimizer
            self._release_primary_store_on_checkpointing = self.config.actor.megatron.get('release_primary_store_on_checkpointing', False)
            if self.rank == 0 and self._is_actor:
                print(f"offloading actor params {self._is_offload_param}, grad {self._is_offload_grad}, optimizer {self._is_offload_optimizer}")
            if self.config.actor.optim.get('optimizer', 'adam') == 'sgd':
                print("use sgd optimizer for actor, disable distributed optimizer")
                self.config.actor.megatron.use_distributed_optimizer = False
            if self._is_actor:
                if self.config.actor.optim.lr_warmup_fraction is not None:
                    assert self.config.actor.optim.lr_warmup_iters == 0, (
                        'can only specify one of lr_warmup_fraction and lr_warmup_iters'
                    )
                if self.config.actor.optim.weight_decay_incr_style == 'constant':
                    assert self.config.actor.optim.start_weight_decay is None
                    assert self.config.actor.optim.end_weight_decay is None
                    if not self.config.model.use_gptmodel or not self.config.model.enable_get_args:
                        self.config.actor.optim.start_weight_decay = self.config.actor.optim.weight_decay
                        self.config.actor.optim.end_weight_decay = self.config.actor.optim.weight_decay
                else:
                    assert self.config.actor.optim.start_weight_decay is not None
                    assert self.config.actor.optim.end_weight_decay is not None
        elif self._is_ref:
            if self.config.ref.get('ppo_micro_batch_size', None):
                self.config.ref.log_prob_micro_batch_size //= mpu.get_data_parallel_world_size()
                self.config.ref.ppo_micro_batch_size_per_gpu = self.config.ref.ppo_micro_batch_size
            self._is_offload_param = self.config.ref.megatron.get('param_offload', False)

    def _build_model_optimizer(self,
                               model_path,
                               optim_config,
                               override_model_config,
                               enable_gradient_checkpointing=False,
                               megatron_config: ModelParallelConfig=None # only for verl legacy
                               ):
        from verl.utils.megatron.optimizer import get_megatron_optimizer
        from megatron.core.models.gpt.gpt_model import ModelType
        from verl.utils.model import print_model_size, update_model_config, get_generation_config
        from verl.utils.megatron_utils import get_model, init_megatron_optim_config, convert_config
        from transformers import AutoConfig

        if self.config.actor.enable_expandable_segments:
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        # Step 1: initialize the tokenizer
        self.local_path = copy_to_local(self.config.model.hf_config)
        self.tokenizer = hf_tokenizer(self.local_path)
        self.processor = hf_processor(
            self.local_path,
            use_fast=True,
            max_pixels=self.config.model.max_pixels,
            min_pixels=self.config.model.min_pixels,
        )

        self.generation_config = get_generation_config(self.local_path)

        if self.use_gptmodel:
            if self.config.model.enable_get_args:
                self._init_hf_config_megatron_args_and_tf_config(self.local_path, self.dtype, override_model_config)
            else:
                logger.warning(
                    '[DEPRECATED] build mcore models directly from TransformerConfig will be deprecated. '
                    'Please set actor_rollout_ref.model.enable_get_args=True to build mcore models from megatron arguments'
                )
                self._init_hf_config_and_tf_config(self.local_path, self.dtype, override_model_config)
        else:
            # TODO(stcy): use self.hf_config instead of actor_model_config?
            actor_model_config = AutoConfig.from_pretrained(self.local_path)
            override_config_kwargs = {
                'bos_token_id': self.tokenizer.bos_token_id,
                'eos_token_id': self.tokenizer.eos_token_id,
                'pad_token_id': self.tokenizer.pad_token_id,
            }
            override_config_kwargs.update(override_model_config)
            update_model_config(actor_model_config, override_config_kwargs=override_config_kwargs)

            self.share_embeddings_and_output_weights = getattr(actor_model_config, "tie_word_embeddings", False)
            self.architectures = getattr(actor_model_config, "architectures", None)
            if self.rank == 0:
                print(f'Model config after override: {actor_model_config}')

        if not self.use_gptmodel and (self.config.actor.reuse_router_logits or self.config.actor.reuse_selected_experts) and \
                self.architectures[0] not in ["Qwen2MoeForCausalLM", "Qwen3MoeForCausalLM", "Qwen3HybridMoEForCausalLM"]:
            logger.warning(
                f'Only Qwen2Moe and Qwen3Moe support reusing router logits or selected experts, but got {self.architectures[0]},'
                'reset `reuse_router_logits` and `reuse_selected_experts` to False'
            )
            self.config.actor.reuse_router_logits = False
            self.config.actor.reuse_selected_experts = False

        if self.use_gptmodel and self.config.actor.reuse_router_logits:
            logger.warning('GPTModel currently not support reusing router logits, reset `reuse_router_logits` to False')
            self.config.actor.reuse_router_logits = False

        if self.config.actor.reuse_router_logits or self.config.actor.reuse_selected_experts:
            tp_size = mpu.get_tensor_model_parallel_world_size()
            sequence_length = self.config.rollout.prompt_length + self.config.rollout.response_length
            if sequence_length % tp_size != 0:
                raise ValueError(f'`reuse_router_logits` and `reuse_selected_experts` needs sequence_length to divide tp_size, but got {sequence_length=}, {tp_size=}')

        if self.config.actor.reuse_router_logits and self.config.actor.reuse_selected_experts:
            raise ValueError('`reuse_router_logits` and `reuse_selected_experts` cannot be both True')

        if self.config.actor.report_router_kl_loss and not self.config.actor.reuse_router_logits:
            raise ValueError('`report_router_kl_loss` can only be True when `reuse_router_logits` is True')

        def megatron_actor_model_provider_gptmodel(pre_process, post_process):
            from verl.models.mcore import init_mcore_model

            parallel_model = init_mcore_model(self.tf_config, self.hf_config, pre_process, post_process, share_embeddings_and_output_weights=self.share_embeddings_and_output_weights, value=False, freeze_moe_router=override_model_config.get("moe_config", {}).get("freeze_moe_router", False))
            parallel_model.cuda()
            return parallel_model

        def megatron_actor_model_provider_verl_model(pre_process, post_process):
            from verl.utils.model import get_parallel_model_from_config
            # vpp is not supported yet because it will hang for some reason. Need debugging
            vpp_rank = mpu.get_virtual_pipeline_model_parallel_rank()  # this will be set inside get_model
            # this_megatron_config = copy.deepcopy(megatron_config)
            # this_megatron_config.virtual_pipeline_model_parallel_rank = vpp_rank
            parallel_model = get_parallel_model_from_config(
                config=actor_model_config,
                megatron_config=megatron_config,
                pre_process=pre_process,
                post_process=post_process,
                share_embeddings_and_output_weights=self.share_embeddings_and_output_weights,
                value=False
            )
            parallel_model.cuda()
            return parallel_model
        
        if self.use_gptmodel:
            megatron_actor_model_provider = megatron_actor_model_provider_gptmodel
        else:
            megatron_actor_model_provider = megatron_actor_model_provider_verl_model

        # Step 3: initialize the megatron model
        if self._is_actor and self._is_rollout:
            actor_module = get_model(megatron_actor_model_provider,
                                     wrap_with_ddp=True,
                                     use_distributed_optimizer=self.config.actor.megatron.use_distributed_optimizer)
            # Initialize the 3D HybridEngine

            print(f'actor_module: {len(actor_module)}')
            if self.config.actor.load_weight and not self.config.actor_debug_mode:
                if self.use_gptmodel:
                    if self.config.model.load_from == 'dist_ckpt':
                        load_mcore_dist_weights(actor_module,
                                                self.config.model.path,
                                                is_value_model=False)
                    elif self.config.model.load_from == 'huggingface':
                        load_megatron_gptmodel_weights(self.config,
                                                    self.hf_config,
                                                    actor_module,
                                                    params_dtype=self.dtype,
                                                    is_value_model=False,
                                                    tf_config=self.tf_config)
                    else:
                        raise NotImplementedError("GPTModel only supports load from dist_ckpt or huggingface.")
                else:
                    if self.config.model.load_from == 'verl':
                        self.hf_config = load_verl_model_weights(
                            self.config,
                            actor_model_config,
                            actor_module,
                        )
                    elif self.config.model.load_from == 'huggingface':
                        self.hf_config = load_megatron_model_weights(
                            self.config,
                            actor_model_config,
                            actor_module,
                            params_dtype=megatron_config.params_dtype,
                            is_value_model=False,
                            megatron_config=megatron_config)
                    else:
                        raise NotImplementedError("Verl Model only supports load from verl or huggingface.")
            else:
                print(f'[actor_debug_mode={self.config.actor_debug_mode}]: skip load actor weight!')
                self.hf_config = actor_model_config

            if self.rank == 0:
                print_model_size(actor_module[0])
            log_gpu_memory_usage("After MegatronPPOActor init", logger=logger)
        elif self._is_ref:
            print(f'self.config.ref.load_weight: {self.config.ref.load_weight}')
            ref_module = get_model(model_provider_func=megatron_actor_model_provider,
                                   model_type=ModelType.encoder_or_decoder,
                                   wrap_with_ddp=False,
                                   use_distributed_optimizer=self.config.ref.megatron.use_distributed_optimizer)
            # ref_module = nn.ModuleList(ref_module)

            if self.config.ref.load_weight and not self.config.actor_debug_mode:  # should align with the actor:
                assert self.config.actor.load_weight == self.config.ref.load_weight
                print(f'load ref weight start')
                if self.use_gptmodel:
                    if self.config.model.load_from == 'dist_ckpt':
                        load_mcore_dist_weights(ref_module,
                                                self.config.model.path,
                                                is_value_model=False)
                    elif self.config.model.load_from == 'huggingface':
                        load_megatron_gptmodel_weights(self.config,
                                                    self.hf_config,
                                                    ref_module,
                                                    params_dtype=self.dtype,
                                                    is_value_model=False,
                                                    tf_config=self.tf_config)
                    else:
                        raise NotImplementedError("GPTModel only supports load from dist_ckpt or huggingface.")
                else:
                    if self.config.model.load_from == 'verl':
                        self.hf_config = load_verl_model_weights(
                            self.config,
                            actor_model_config,
                            ref_module,
                        )
                    elif self.config.model.load_from == 'huggingface':
                        self.hf_config = load_megatron_model_weights(
                            self.config,
                            actor_model_config,
                            ref_module,
                            params_dtype=megatron_config.params_dtype,
                            is_value_model=False,
                            megatron_config=megatron_config
                        )
                    else:
                        raise NotImplementedError("Verl Model only supports load from verl or huggingface.")
                log_gpu_memory_usage('After ref module init', logger=logger)
            else:
                print(f'[actor_debug_mode={self.config.actor_debug_mode}]: skip load ref weight!')
            
            return ref_module, self.hf_config

        # TODO: add more optimizer args into config
        if self._is_actor:
            optim_config = init_megatron_optim_config(optim_config)
            actor_optimizer = get_megatron_optimizer(model=actor_module, config=optim_config)
            if self.config.model.use_gptmodel and self.config.model.enable_get_args:
                from megatron.training.training import get_optimizer_param_scheduler
                actor_opt_param_scheduler = get_optimizer_param_scheduler(actor_optimizer)
            else:
                from verl.utils.megatron.optimizer import get_optimizer_param_scheduler
                actor_opt_param_scheduler = get_optimizer_param_scheduler(actor_optimizer, self.config.actor)
        else:
            optim_config = None
            actor_optimizer = None
            actor_opt_param_scheduler = None

        log_gpu_memory_usage('After actor optimizer init', logger=logger)
        if self.config.actor.enable_expandable_segments:
            torch.cuda.memory._set_allocator_settings("expandable_segments:False")
        return actor_module, actor_optimizer, actor_opt_param_scheduler, self.hf_config, optim_config

    def _build_rollout(self, trust_remote_code=False, megatron_config=None):
        from torch.distributed.device_mesh import init_device_mesh

        if self.use_gptmodel:
            layer_name_mapping = {
                "qkv_layer_name": "self_attention.linear_qkv.",
                "gate_proj_layer_name": "linear_fc1.weight",
                "audio_qkv_layer_name": "self_attention.linear_qkv.",
                "audio_gate_proj_layer_name": "linear_fc1.",
            }
        else:
            layer_name_mapping = {
                "qkv_layer_name":
                    self.config.rollout.layer_name_map.get("qkv_layer_name", "qkv"),
                "gate_proj_layer_name":
                    self.config.rollout.layer_name_map.get("gate_proj_layer_name", "linear_fc1.weight"),
            }

        # TODO(stcy): compatible with gptmodel
        # NOTE(sgm): If the QKV and gate_up projection layer are concate together in actor,
        # we will reorganize their weight format when resharding from actor to rollout.

        def offload_actor_param():
            if self._is_offload_param:
                self._offload(
                    self.memory_manager,
                    self._is_offload_param,
                    False,
                    False,
                    'after sync weights from actor to vllm/sglang')
                pass

        if self.config.actor_debug_mode:
            print(f'[actor_debug_mode={self.config.actor_debug_mode}]: skip build rollout!')
            return None, None
        elif self.config.rollout.name == 'vllm':
            from verl.workers.rollout.vllm_rollout import vLLMRollout, vLLMRolloutOmni
            from verl.workers.sharding_manager.megatron_vllm import MegatronVLLMShardingManager
            from torch.distributed.device_mesh import init_device_mesh

            # NOTE(sgm): If the QKV and gate_up projection layer are concate together in actor,
            # we will reorganize their weight format when resharding from actor to rollout.

            from verl.third_party.vllm.vllm_spmd import megatron_to_vllm_load_weights

            infer_tp = self.config.rollout.tensor_model_parallel_size
            dp = self.world_size // infer_tp
            assert self.world_size % infer_tp == 0, f'rollout world_size: {self.world_size} is not divisible by infer_tp: {infer_tp}'
            rollout_device_mesh = init_device_mesh('cuda', mesh_shape=(dp, infer_tp), mesh_dim_names=['dp', 'infer_tp'])


            local_path = self.config.model.hf_config
            rollout_cls = vLLMRolloutOmni if (self.is_omni_model or self.is_visual_model) else vLLMRollout
            rollout = rollout_cls(model_path=local_path,
                                config=self.config.rollout,
                                tokenizer=self.tokenizer,
                                processor=self.processor,
                                model_hf_config=self.actor_model_config,
                                device_mesh=rollout_device_mesh)

            log_gpu_memory_usage('After building vllm rollout', logger=logger)

            # patch weight loader. no need to patch for gptmodel
            if not self.use_gptmodel:
                from vllm.model_executor.models import qwen2, qwen2_moe
                from verl.third_party.vllm.vllm_spmd.megatron_to_vllm_load_weights import qwen2_load_weights, qwen2_moe_load_weights
                qwen2.Qwen2Model.load_weights = qwen2_load_weights
                qwen2_moe.Qwen2MoeForCausalLM.load_weights = qwen2_moe_load_weights

            if rollout.inference_engine.llm_engine.model_config.quantization:
                from verl.third_party.vllm.vllm_spmd.megatron_to_vllm_load_weights import patch_weight_loader_for_fp8
                assert self.use_gptmodel == False, "GPTModel don't support quatization yet."
                if rollout.inference_engine.llm_engine.vllm_config.quant_config.weight_block_size is not None:
                    patch_weight_loader_for_fp8(quant_method="block")
                    logger.info("TONGYI: block-wise fp8 quantization is applied in rollout.")
                else:
                    patch_weight_loader_for_fp8(quant_method="tensor")
                    logger.info("TONGYI: per-tensor fp8 quantization is applied in rollout.")

            from verl.models.mcore import get_mcore_weight_converter
            weight_converter = get_mcore_weight_converter(self.actor_model_config, self.dtype, self.tf_config) if self.use_gptmodel else None
            # TODO(stcy): compatible with gptmodel
            sharding_manager = MegatronVLLMShardingManager(
                inference_engine=rollout.inference_engine,
                model_config=self.actor_model_config if not self.is_omni_model else self.actor_model_config.thinker_config.text_config,
                tf_config=self.tf_config if self.use_gptmodel else None,
                layer_name_mapping=layer_name_mapping,
                actor_module=self.actor.actor_module,
                device_mesh=rollout_device_mesh,
                use_gptmodel=self.use_gptmodel, 
                megatron_config=megatron_config,
                weight_converter=weight_converter,
                offload_actor_params_func=offload_actor_param if self._is_offload_param else None
            )
            log_gpu_memory_usage("After building sharding manager", logger=logger)
        elif self.config.rollout.name == 'sglang' or self.config.rollout.name == 'sglang_server':
            from verl.workers.rollout.sglang_rollout import SGLangRollout

            # NOTE(linjunrong): Due to recent fp8 support in SGLang. Now importing any symbol relate to SGLang's model_runner would check CUDA device capability.
            # However, due to verl's setting, the main process of ray can not find any CUDA device, which would potentially lead to:
            # "RuntimeError: No CUDA GPUs are available".
            # For this reason, sharding_manager.__init__ should not import FSDPSGLangShardingManager and we import it here use the abs path.
            # check: https://github.com/sgl-project/sglang/blob/00f42707eaddfc2c0528e5b1e0094025c640b7a0/python/sglang/srt/layers/quantization/fp8_utils.py#L76
            from verl.workers.sharding_manager.megatron_sglang import MegatronSGLangShardingManager
            from torch.distributed.device_mesh import init_device_mesh
            sglang_version = version("sglang")
            assert vs.parse(sglang_version) >= vs.parse("0.4.8")
            if not self.use_gptmodel:
                os.environ.setdefault("SGLANG_LOAD_FROM_MEGATRON", "true")
            if is_fp8_rollout(self.actor_model_config):
                logger.info("TONGYI: enable fp8_rollout")
                os.environ.setdefault("SGLANG_USE_FP8_IN_VERL", "true")
                os.environ.setdefault("SGLANG_DEEPEP_BF16_DISPATCH", "false")
            else:
                os.environ.setdefault("SGLANG_DEEPEP_BF16_DISPATCH", "true")
            infer_tp = self.config.rollout.tensor_model_parallel_size
            dp = self.world_size // infer_tp
            assert self.world_size % infer_tp == 0, f"rollout world_size: {self.world_size} is not divisible by infer_tp: {infer_tp}"
            rollout_device_mesh = init_device_mesh("cpu", mesh_shape=(dp, infer_tp, 1), mesh_dim_names=("dp", "tp", "pp"))

            local_path = self.config.model.hf_config
            log_gpu_memory_usage(f'Before building {self.config.rollout.name} rollout', logger=None)
            rollout = SGLangRollout(actor_module=local_path,
                                    config=self.config.rollout,
                                    tokenizer=self.tokenizer,
                                    model_hf_config=self.actor_model_config,
                                    device_mesh=rollout_device_mesh,
                                    use_server=self.config.rollout.name == 'sglang_server')
            log_gpu_memory_usage(f'After building {self.config.rollout.name} rollout', logger=logger)

            # perform weight resharding between actor and rollout
            from verl.models.mcore import get_mcore_weight_converter
            weight_converter = get_mcore_weight_converter(self.actor_model_config, self.dtype, self.tf_config) if self.use_gptmodel else None
            sharding_manager = MegatronSGLangShardingManager(
                actor_module=self.actor.actor_module,
                inference_engine=rollout.inference_engine,
                model_config=self.actor_model_config,
                megatron_config=megatron_config,
                tf_config=self.tf_config if self.use_gptmodel else None,
                layer_name_mapping=layer_name_mapping,
                device_mesh=rollout_device_mesh,
                weight_converter=weight_converter,
                use_gptmodel=self.use_gptmodel,
                fp8_rollout=is_fp8_rollout(self.actor_model_config),
                offload_actor_params_func=offload_actor_param if self._is_offload_param else None,
                bucket_size_mb=self.config.rollout.param_sync_bucket_size_mb,
                param_sync_with_overlapped_buckets=self.config.rollout.name == 'sglang_server' and self.config.rollout.param_sync_with_overlapped_buckets,
            )
            log_gpu_memory_usage('After building sharding manager', logger=logger)
        else:
            raise NotImplementedError('Only vllmRollout and sglangRollout are supported with Megatron now')

        return rollout, sharding_manager


    def _offload(
        self,
        memory_manager,
        offload_param=False,
        offload_grad=False,
        offload_optimizer=False,
        message="",
    ):
        log_gpu_memory_usage('Offloading ' + message, logger=logger)

        if offload_grad:
            memory_manager.free_grad_buffers()
        if offload_optimizer:
            memory_manager.offload_megatron_optimizer()
        if offload_param:
            memory_manager.offload_weights()

        clear_global_variables()
        torch.cuda.empty_cache()
        log_gpu_memory_usage('Offloaded ' + message, logger=logger)


    def _onload(
        self,
        memory_manager,
        onload_param=False,
        onload_grad=False,
        onload_optimizer=False,
        release_primary_store=False,
        message="",
    ):
        log_gpu_memory_usage('Onloading ' + message, logger=logger)

        if onload_param:
            memory_manager.onload_weights(release_primary_store=release_primary_store)
        if onload_grad:
            memory_manager.build_grad_buffers()
        if onload_optimizer:
            memory_manager.load_megatron_optimizer(torch.cuda.current_device(), release_primary_store=release_primary_store)

        torch.cuda.empty_cache()
        log_gpu_memory_usage('Onloaded ' + message, logger=logger)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def maybe_finalize_async_save(self, async_save: bool = False, blocking: bool = False):
        """ Finalizes active async save calls.

        Args:
            async_save (bool, optional): whether to use async ckpt save.
            blocking (bool, optional): if True, will wait until all active requests
                are done. Otherwise, finalizes only the async request that already
                finished. Defaults to False.
        """
        if not async_save:
            return
        if blocking and self.checkpoint_manager._async_calls_queue.get_num_unfinalized_calls() > 0:
            print('Unfinalized async checkpoint saves. Finalizing them synchronously now.')
        self.checkpoint_manager._async_calls_queue.maybe_finalize_async_calls(blocking)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        if self.config.actor.megatron.sequence_parallel:
            os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
        if self.config.model.get('external_lib', None) is not None:
            # This is used to import external_lib into the huggingface systems
            import importlib
            importlib.import_module(self.config.model.external_lib)

        from omegaconf import OmegaConf
        from verl.utils.torch_dtypes import PrecisionType
        override_model_config = OmegaConf.to_container(self.config.model.get('override_config', OmegaConf.create()))
        self.param_dtype = torch.bfloat16
        # TODO(stcy): compatible with gptmodel
        log_gpu_memory_usage("Before init actor model and optimizer", logger=logger)
        self.dtype = PrecisionType.to_dtype(self.param_dtype)

        if not self.use_gptmodel:
            megatron_config = OmegaConf.create({
                'sequence_parallel': self.config.actor.megatron.get('sequence_parallel', True),
                'param_dtype': PrecisionType.to_str(self.param_dtype),
                'tensor_model_parallel_size': mpu.get_tensor_model_parallel_world_size(),
                'expert_model_parallel_size': mpu.get_expert_model_parallel_world_size(),
                'context_parallel_size': mpu.get_context_parallel_world_size(),
                'pipeline_model_parallel_rank': mpu.get_pipeline_model_parallel_rank(),
                'pipeline_model_parallel_size': mpu.get_pipeline_model_parallel_world_size(),
                'first_pipeline_num_layers': self.config.actor.megatron.get('first_pipeline_num_layers', None),
                'last_pipeline_num_layers': self.config.actor.megatron.get('last_pipeline_num_layers', None),
                'virtual_pipeline_model_parallel_rank': mpu.get_virtual_pipeline_model_parallel_rank(),
                'virtual_pipeline_model_parallel_size': mpu.get_virtual_pipeline_model_parallel_world_size()
            })

            megatron_config = init_model_parallel_config(megatron_config)
            megatron_config.enable_gradient_checkpointing = getattr(self.config.model, 'enable_gradient_checkpointing', False)
            megatron_config.recompute_num_layers = getattr(self.config.model, 'recompute_num_layers', None)
            megatron_config.moe_layer_recompute = getattr(self.config.model, 'moe_layer_recompute', False)
            setattr(megatron_config, 'calculate_per_token_loss', self.config.actor.get('use_true_token_loss', False))
            if megatron_config.enable_gradient_checkpointing:
                if megatron_config.recompute_num_layers is None and megatron_config.moe_layer_recompute is False:
                    megatron_config.recompute_num_layers = 1
                    print(f'[DEPRECATED]: default recompute_num_layers to 1 for compatibility. the recompute_num_layers will be default to None in the future!')
                elif megatron_config.recompute_num_layers and megatron_config.moe_layer_recompute:
                    raise ValueError(
                        "When enable_gradient_checkpointing == True, setting both recompute_num_layers and moe_layer_recompute "
                        "would result in multiple recomputations over moe layers, please disable one of them."
                    )

        if self._is_actor or self._is_rollout:
            # we need the model for actor and rollout
            if self._is_actor:
                optim_config = self.config.actor.optim
            else:
                optim_config = None
            self.actor_module, self.actor_optimizer, self.actor_opt_param_scheduler, \
            self.actor_model_config, self.actor_optim_config = self._build_model_optimizer(
                model_path=self.config.model.path,
                megatron_config=None if self.use_gptmodel else megatron_config,
                optim_config=optim_config,
                override_model_config=override_model_config
            )
            if self.config.actor.get('enable_megatron_communication_warmup', False):
                with Timer(name='megatron_communication_warmup', logger=None) as t:
                    warmup_megatron_communication(hf_config=self.hf_config, megatron_config=self.tf_config if self.use_gptmodel else megatron_config, seq_length=self.config.actor.ppo_max_token_len_per_gpu)
                logger.info(f'TONGYI: megatron communication warmup pre_launch_communication takes {t.last} seconds')

        if self._is_actor:
            if self.config.actor.get('enable_linear_attention_warmup', False):
                if self.use_gptmodel:
                    with Timer(name='triton_kernel_warmup', logger=None) as t:
                        warmup_linear_attention_triton_kernels(
                            hf_config=self.hf_config,
                            megatron_config=self.tf_config,
                            batch_size=self.config.actor.get('ppo_micro_batch_size_per_gpu'),
                            multi_shape_warmup=self.config.actor.get('multi_shape_warmup', False),
                        )
                    logger.info(f'TONGYI: triton kernel warmup takes {t.last} seconds')
                else:
                    logger.warning("TONGYI: enable_linear_attention_warmup won't have any effect on verl models. Please set use_gptmodel=True")
    
            self.actor = MegatronPPOActor(
                config=self.config.actor,
                model_config=self.actor_model_config,
                hf_config=self.hf_config,
                tf_config=self.tf_config if self.use_gptmodel else None,
                megatron_config=None if self.use_gptmodel else megatron_config,
                actor_module=self.actor_module,
                actor_optimizer=self.actor_optimizer,
                actor_optimizer_config=self.actor_optim_config,
                actor_opt_param_scheduler=self.actor_opt_param_scheduler,
                use_gptmodel=self.use_gptmodel,
                enable_get_args=self.enable_get_args,
                tokenizer=self.tokenizer,
                is_omni_model=self.is_omni_model,
                is_visual_model=self.is_visual_model)
            if self._is_offload:
                self.memory_manager = MegatronTrainerMemoryManager(
                    self.actor_module,
                    self.actor_optimizer,
                    self.config.actor.megatron.use_distributed_optimizer,
                    self.config.actor.megatron.accumulate_allreduce_grads_in_fp32,
                    self.param_dtype,
                    self.config.actor.megatron.bucket_size_mb_in_memory_manager,
                )

                self._offload(
                    self.memory_manager,
                    self._is_offload_param,
                    self._is_offload_grad,
                    self._is_offload_optimizer,
                    'actor during init',
                )

        if self._is_rollout:
            self.rollout, self.sharding_manager = self._build_rollout(trust_remote_code=self.config.model.get("trust_remote_code", False), megatron_config=None if self.use_gptmodel else megatron_config)
            

        # vllm/sglang need to set NCCL_CUMEM_ENABLE=0, see https://github.com/NVIDIA/nccl/issues/1234
        # sglang only tp0 set NCCL_CUMEM_ENABLE=0, to make all rank consistent, here set NCCL_CUMEM_ENABLE=0 manually(1 will cause nccl init too slow).
        os.environ["NCCL_CUMEM_ENABLE"] = "0"
        # sglang will set CUDA_DEVICE_MAX_CONNECTIONS=4
        if self.config.actor.megatron.sequence_parallel:
            os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"

        if self._is_ref:
            self.ref_module, self.ref_model_config = self._build_model_optimizer(
                model_path=self.config.model.path,
                megatron_config=None if self.use_gptmodel else megatron_config,
                optim_config=None,
                override_model_config=override_model_config,
            )
            log_gpu_memory_usage('After ref model init', logger=logger)
            self.ref_policy = MegatronPPOActor(config=self.config.ref,
                                               model_config=self.ref_model_config,
                                               hf_config=self.hf_config,
                                               tf_config=self.tf_config if self.use_gptmodel else None,
                                               megatron_config=None if self.use_gptmodel else megatron_config,
                                               actor_module=self.ref_module,
                                               actor_optimizer=None,
                                               actor_optimizer_config=None,
                                               actor_opt_param_scheduler=None,
                                               use_gptmodel=self.use_gptmodel,
                                               enable_get_args=self.enable_get_args,
                                               tokenizer=self.tokenizer,
                                               is_omni_model=self.is_omni_model,
                                               is_visual_model=self.is_visual_model)
            if self._is_offload_param:
                offload_megatron_param_and_grad(self.ref_module, self._is_offload_grad)

        if self._is_actor:
            self.flops_counter = FlopsCounter(self.actor_model_config)
            self.checkpoint_manager = MegatronCheckpointManager(
                config=self.config,
                model_config=self.actor_model_config,
                role='actor',
                model=self.actor_module,
                arch=self.architectures[0],
                hf_config=self.hf_config,
                param_dtype=self.param_dtype,
                share_embeddings_and_output_weights=self.share_embeddings_and_output_weights,
                tokenizer=self.tokenizer,
                optimizer=self.actor_optimizer,
                use_distributed_optimizer=self.config.actor.megatron.use_distributed_optimizer,
                opt_param_scheduler=self.actor_opt_param_scheduler,
                checkpoint_config=self.config.actor.checkpoint
            )

        torch.cuda.empty_cache()
        log_gpu_memory_usage('After init_model finish', logger=logger)

    @register(dispatch_mode=Dispatch.MEGATRON_COMPUTE_PROTO, blocking=False)
    def update_actor(self, data: DataProto):
        if self.config.actor.enable_expandable_segments:
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        assert self._is_actor

        if self._is_offload:
            with Timer(name='onload_update_actor', logger=None) as onload_timer:
                self._onload(
                    self.memory_manager,
                    onload_param=self._is_offload_param,
                    onload_grad=self._is_offload_grad,
                    onload_optimizer=self._is_offload_optimizer,
                    message='before update policy'
                )
            onload_elapsed = onload_timer.last
        else:
            log_gpu_memory_usage('Before update policy', logger=logger)
        
        if 'multi_modal_inputs' in data.non_tensor_batch:
            data.non_tensor_batch['multi_modal_inputs'] = parallel_get(
                data.non_tensor_batch['multi_modal_inputs'],
                return_numpy_object=True
            )

        # in order to align traj slicing with the original logic (on-policy/off-policy)
        expand_ratio = data.meta_info.get('expand_ratio', 1)
        self.config.actor.ppo_mini_batch_size *= expand_ratio
        logger.info(f"TONGYI: when update actor, get expand ratio {expand_ratio}, and expand the mini batch to {self.config.actor.ppo_mini_batch_size}")

        data.meta_info['mini_batch_size'] = self.config.actor.ppo_mini_batch_size
        data.meta_info['micro_batch_size'] = self.config.actor.ppo_micro_batch_size_per_gpu
        data.meta_info['max_token_len'] = self.config.actor.ppo_max_token_len_per_gpu
        data.meta_info['use_dynamic_bsz'] = self.config.actor.use_dynamic_bsz
        data.meta_info['use_strict_seqlen_balancing'] = self.config.actor.get('use_strict_seqlen_balancing', False)
        # update_actor do not need to output router_logits或selected_experts
        # in case compute router_kl_loss
        data.meta_info['output_router_logits'] = self.config.actor.report_router_kl_loss
        
        if self.config.actor.reuse_router_logits:
            with Timer(name='load_router_logits', logger=None) as timer:
                if self.config.actor.get('old_router_tmp_path', None) is None:
                    tmp_path = 'CPU memory'
                    data.batch['past_router_logits'] = self.past_router_logits
                else:
                    dp_rank = mpu.get_data_parallel_rank()
                    tp_rank = mpu.get_tensor_model_parallel_rank()
                    pp_rank = mpu.get_pipeline_model_parallel_rank()
                    tmp_path = os.path.join(self.config.actor.old_router_tmp_path, f'{dp_rank}_{tp_rank}_{pp_rank}_router_logits_output.pkl')
                    data.batch['past_router_logits'] = torch.load(tmp_path)
            load_time = timer.last
            log_rank0(f'TONGYI: Loading past_router_logits from {tmp_path}, takes {load_time} seconds', logger=logger)

        if self.config.actor.reuse_selected_experts:
            with Timer(name='load_selected_experts', logger=None) as timer:
                if self.config.actor.get('old_router_tmp_path', None) is None:
                    tmp_path = 'CPU memory'
                    data.batch['past_selected_experts'] = self.past_selected_experts
                else:
                    dp_rank = mpu.get_data_parallel_rank()
                    tp_rank = mpu.get_tensor_model_parallel_rank()
                    pp_rank = mpu.get_pipeline_model_parallel_rank()
                    tmp_path = os.path.join(self.config.actor.old_router_tmp_path, f'{dp_rank}_{tp_rank}_{pp_rank}_selected_experts_output.pkl')
                    data.batch['past_selected_experts'] = torch.load(tmp_path)
            load_time = timer.last
            log_rank0(f'TONGYI: Loading past_selected_experts from {tmp_path}, takes {load_time} seconds', logger=logger)

        dataloader, mini_batch_size = self.actor.make_minibatch_iterator(data=data, ret_minibatch_size=True)
        with Timer(name='update_policy', logger=None) as timer:
            metrics = self.actor.update_policy(dataloader=dataloader)
        # For conveniens sake, fetch cost of param sync here, which occurs before generation, not here
        # if resuming generation.pb, set timing_param_sync default 0.0
        metrics["timing_s/param_sync"] = self.sharding_manager.timing_param_sync
        metrics['actor/mini_batch_size'] = mini_batch_size
        delta_time = metrics['timing_s/update_policy/forward-backward'] if self.use_gptmodel else timer.last
        global_num_tokens = data.meta_info['global_token_num']
        estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
        metrics['mfu/actor'] = estimated_flops * self.config.actor.ppo_epochs / promised_flops / self.world_size

        # TODO: here, we should return all metrics
        output = DataProto(meta_info={'metrics': metrics})
        output = output.to('cpu')
        del dataloader
        del data

        if self._is_offload:
            with Timer(name='offload_update_actor', logger=None) as offload_timer:
                self._offload(
                    self.memory_manager,
                    self._is_offload_param,
                    self._is_offload_grad,
                    self._is_offload_optimizer,
                    'after update policy'
                )
            offload_elapsed = offload_timer.last
            output.meta_info['metrics']['timing_s/update_policy/mem_onload'] = onload_elapsed
            output.meta_info['metrics']['timing_s/update_policy/mem_offload'] = offload_elapsed

        else:
            log_gpu_memory_usage('After update policy', logger=logger)
            torch.cuda.empty_cache()

        if self.config.actor.enable_expandable_segments:
            torch.cuda.memory._set_allocator_settings("expandable_segments:False")
        
        # in order to align traj slicing with the original logic (on-policy/off-policy)
        self.config.actor.ppo_mini_batch_size = self.config.actor.ppo_mini_batch_size // expand_ratio
        logger.info(f"TONGYI: after update, set the mini batch back to {self.config.actor.ppo_mini_batch_size}")

        return output

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO_WITH_PR)
    def generate_sequence_chunks(self, prompts: DataProto):
        if self.config.rollout.tensor_model_parallel_size != 1:
            from verl.protocol import broadcast_data_proto
            if self.config.rollout.name == 'sglang' or self.config.rollout.name == 'sglang_server':
                group = self.sharding_manager.device_mesh["tp"].get_group()
            elif self.config.rollout.name == 'vllm':
                group = self.sharding_manager.infer_tp_group
            broadcast_data_proto(prompts, group, torch.distributed.get_rank() // self.config.rollout.tensor_model_parallel_size * self.config.rollout.tensor_model_parallel_size)

        assert self._is_rollout

        if self._is_offload_param:
            self._onload(
                self.memory_manager,
                onload_param=self._is_offload_param,
                onload_grad=False,
                onload_optimizer=False,
                message='before entering sharding manager'
            )
        meta_info = {
            'eos_token_id':
                self.generation_config.eos_token_id
                if self.generation_config is not None else self.tokenizer.eos_token_id,
            'pad_token_id':
                self.generation_config.pad_token_id
                if self.generation_config is not None else self.tokenizer.pad_token_id,
        }
        prompts.meta_info.update(meta_info)
        with self.sharding_manager:
            log_gpu_memory_usage('After entering sharding manager', logger=logger)
            output = self.rollout.generate_sequence_chunks(prompts=prompts)
            log_gpu_memory_usage('After rollout generation', logger=logger)
            output = self.sharding_manager.postprocess_data_pr(output)

        # clear kv cache
        torch.cuda.empty_cache()
        log_gpu_memory_usage('After recompute log prob', logger=logger)
        return output

    @register(dispatch_mode=Dispatch.GENERATOR)
    def generate_sequences_async(self, prompts: DataProto = None, *args, **kwargs):
        assert self._is_rollout
        if not hasattr(self, '_generator'):
                self._generator = None

        if self._generator is None:
            if self._is_offload_param:
                self._onload(
                    self.memory_manager,
                    onload_param=self._is_offload_param,
                    onload_grad=False,
                    onload_optimizer=False,
                    message='before entering sharding manager'
                )
            if self.config.rollout.tensor_model_parallel_size != 1:
                from verl.protocol import broadcast_data_proto
                if self.config.rollout.name == 'sglang' or self.config.rollout.name == 'sglang_server':
                    group = self.sharding_manager.device_mesh["tp"].get_group()
                elif self.config.rollout.name == 'vllm':
                    group = self.sharding_manager.infer_tp_group
                broadcast_data_proto(prompts, group, torch.distributed.get_rank() // self.config.rollout.tensor_model_parallel_size * self.config.rollout.tensor_model_parallel_size)
            meta_info = {
                'eos_token_id':
                    self.generation_config.eos_token_id
                    if self.generation_config is not None else self.tokenizer.eos_token_id,
                'pad_token_id':
                    self.generation_config.pad_token_id
                    if self.generation_config is not None else self.tokenizer.pad_token_id,
            }
            prompts.meta_info.update(meta_info)
            self.sharding_manager.__enter__()
            log_gpu_memory_usage('After entering sharding manager', logger=logger)
            self._generator = self.rollout.generate_sequences_async(prompts=prompts)
            return None
        try:
            output = next(self._generator)
            if output is None:
                raise StopIteration
            output = self.sharding_manager.postprocess_data_pr(output)
            return output.to('cpu')
        except StopIteration:
            self._generator = None
            self.sharding_manager.__exit__(None, None, None)
            torch.cuda.empty_cache()
            log_gpu_memory_usage('After generate sequences', logger=logger)
            return None
        except Exception as e:
            print(e)
            self.sharding_manager.__exit__(None, None, None)
            return None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def collect_server_url(self):
        return self.rollout.get_server_url()

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts: DataProto):
        assert self._is_rollout
        if self._is_offload_param:
            self._onload(
                self.memory_manager,
                onload_param=self._is_offload_param,
                onload_grad=False,
                onload_optimizer=False,
                message='before entering sharding manager'
            )
        
        if self.config.rollout.lazy_process_data:
            prompts = batch_process_data(prompts, self.tokenizer, self.processor, max_prompt_length=self.config.rollout.prompt_length)
            if 'multi_modal_inputs' in prompts.non_tensor_batch:
                multi_modal_inputs = prompts.non_tensor_batch['multi_modal_inputs']
                prompts.non_tensor_batch['multi_modal_inputs'] = parallel_put(multi_modal_inputs, return_numpy_object=True)

        prompts.batch = prompts.batch.cuda()
        meta_info = {
            'eos_token_id':
                self.generation_config.eos_token_id
                if self.generation_config is not None else self.tokenizer.eos_token_id,
            'pad_token_id':
                self.generation_config.pad_token_id
                if self.generation_config is not None else self.tokenizer.pad_token_id,
        }
        prompts.meta_info.update(meta_info)
        with self.sharding_manager:
            # if self._is_offload_param:
            #     offload_megatron_model_to_cpu(self.actor_module)
            # if self._is_offload_optimizer:
            #     offload_megatron_optimizer(self.actor_optimizer)
            log_gpu_memory_usage('After entering sharding manager', logger=logger)

            prompts = self.sharding_manager.preprocess_data(prompts)
            output = self.rollout.generate_sequences(prompts=prompts)

            log_gpu_memory_usage('After rollout generation', logger=logger)

            output = self.sharding_manager.postprocess_data(output)

        output = output.to('cpu')
        # clear kv cache
        torch.cuda.empty_cache()
        log_gpu_memory_usage('After generate_sequences', logger=logger)
        return output

    @register(dispatch_mode=Dispatch.MEGATRON_COMPUTE_PROTO, blocking=False)
    def compute_ref_log_prob(self, data: DataProto):
        if self.config.actor.enable_expandable_segments:
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        assert self._is_ref
        if self._is_offload_param:
            load_megatron_param_and_grad(self.ref_module, torch.cuda.current_device(), self._is_offload_grad)
            log_gpu_memory_usage('After load ref params and grad during compute_ref_log_prob', logger=logger)

        if 'multi_modal_inputs' in data.non_tensor_batch:
            data.non_tensor_batch['multi_modal_inputs'] = parallel_get(
                data.non_tensor_batch['multi_modal_inputs'],
                return_numpy_object=True
            )

        data = data.to("cuda")
        # align mini_batch_size with actor for dynamic_bsz
        data.meta_info['mini_batch_size'] = self.config.actor.ppo_mini_batch_size
        data.meta_info['micro_batch_size'] = self.config.actor.ppo_micro_batch_size_per_gpu
        data.meta_info['max_token_len'] = self.config.actor.ppo_max_token_len_per_gpu
        data.meta_info['use_dynamic_bsz'] = self.config.actor.use_dynamic_bsz
        data.meta_info['use_strict_seqlen_balancing'] = self.config.actor.get('use_strict_seqlen_balancing', False)
        data.meta_info['temperature'] = self.config.rollout.temperature
        output, entropy, metrics, *_ = self.ref_policy.compute_log_prob(data=data)
        ref_log_prob_metrics = {
            f'timing_s/ref_{key}': value for key, value in metrics.items()
        }
        output = DataProto.from_dict(
            tensors={
                'ref_log_prob': output.to('cpu'),
                'ref_entropy': entropy.to('cpu')},
            meta_info={
                'ref_log_prob_metrics': ref_log_prob_metrics,
            }
        )
        data = data.to('cpu')
        del data
        if self._is_offload_param:
            offload_megatron_param_and_grad(self.ref_module, self._is_offload_grad)
            log_gpu_memory_usage('After offload ref params and grad during compute_ref_log_prob', logger=logger)
        torch.cuda.empty_cache()
        if self.config.actor.enable_expandable_segments:
            torch.cuda.memory._set_allocator_settings("expandable_segments:False")
        return output

    @register(dispatch_mode=Dispatch.MEGATRON_COMPUTE_PROTO, blocking=False)
    def compute_log_prob(self, data: DataProto):
        if self.config.actor.enable_expandable_segments:
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        assert self._is_actor

        if self._is_offload_param:
            with Timer(name='onload_compute_log_prob', logger=None) as onload_timer:
                self._onload(
                    self.memory_manager,
                    onload_param=self._is_offload_param,
                    onload_grad=False,
                    onload_optimizer=False,
                    message='before recompute log prob'
                )
            onload_elapsed = onload_timer.last
        
        if 'multi_modal_inputs' in data.non_tensor_batch:
            data.non_tensor_batch['multi_modal_inputs'] = parallel_get(
                data.non_tensor_batch['multi_modal_inputs'],
                return_numpy_object=True
            )

        data = data.to('cuda')

        # in order to align traj slicing with the original logic (on-policy/off-policy)
        expand_ratio = data.meta_info.get("expand_ratio", 1)
        self.config.actor.ppo_mini_batch_size *= expand_ratio
        logger.info(f"TONGYI: when compute log prob, get expand ratio {expand_ratio}, and expand the mini batch to {self.config.actor.ppo_mini_batch_size}")

        # we should always recompute old_log_probs when it is HybridEngine
        # align mini_batch_size with actor for dynamic_bsz
        data.meta_info['mini_batch_size'] = self.config.actor.ppo_mini_batch_size
        data.meta_info['micro_batch_size'] = self.config.actor.ppo_micro_batch_size_per_gpu
        data.meta_info['max_token_len'] = self.config.actor.ppo_max_token_len_per_gpu
        data.meta_info['use_dynamic_bsz'] = self.config.actor.use_dynamic_bsz
        data.meta_info['use_strict_seqlen_balancing'] = self.config.actor.get('use_strict_seqlen_balancing', False)
        data.meta_info['temperature'] = self.config.rollout.temperature
        data.meta_info['output_router_logits'] = self.config.actor.reuse_router_logits
        # output_selected_experts=True for r2, False for r3
        data.meta_info['output_selected_experts'] = self.config.actor.reuse_selected_experts if not data.meta_info.get('replay_rollout_experts', False) else False

        if data.meta_info.get('replay_rollout_experts', False) and self.config.actor.reuse_selected_experts:
            tp_and_cp_rank = mpu.get_tensor_and_context_parallel_rank()
            tp_and_cp_size = mpu.get_tensor_and_context_parallel_world_size()
            num_layers_of_pipeline_stage, offset = mpu.get_pipeline_num_layers_per_stage_and_offset(self.tf_config)
            global_step = data.meta_info['global_step']
            def load_experts_parallel(uids, base_dir, max_workers=None):
                def _load_sliced(uid):
                    path = f"{base_dir}/global_step_{global_step}/{uid}/ids.pt"
                    full_experts = torch.load(path)

                    seq_len = full_experts.size(0) # [seq_len, num_layers, num_tokens]
                    cp_chunk = seq_len // tp_and_cp_size

                    sliced_expert = full_experts[
                        cp_chunk * tp_and_cp_rank : cp_chunk * (tp_and_cp_rank + 1),
                        offset : offset + num_layers_of_pipeline_stage,
                        :,
                    ].clone()

                    del full_experts

                    return sliced_expert
                
                if max_workers is None:
                    max_workers = min(16, os.cpu_count())
                
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    expert_list = list(executor.map(_load_sliced, uids))
                
                # combine
                output_selected_experts = torch.stack(expert_list, dim=0)

                return output_selected_experts

            # [batch, seq_len/(tp*cp), num_layers/pp, num_tokens]
            output_selected_experts = load_experts_parallel(data.non_tensor_batch['traj_uid'], self.config.rollout.select_expert_save_dir)
            log_rank0(f"After processed RRR: {output_selected_experts.shape=} {tp_and_cp_rank=} {tp_and_cp_size=} {num_layers_of_pipeline_stage=} {offset=}", logger=logger)
            data.batch['past_selected_experts'] = output_selected_experts
            old_log_probs, old_entropy, metrics, output_router_logits, _ = self.actor.compute_log_prob(data=data)
        else:
            # recompute log_prob
            old_log_probs, old_entropy, metrics, output_router_logits, output_selected_experts = self.actor.compute_log_prob(data=data)
            
        old_log_prob_metrcis = {
            f'timing_s/old_{key}': value for key, value in metrics.items()
        }
        output = DataProto.from_dict(
            tensors={
                'old_log_probs': old_log_probs.to('cpu'),
                'old_entropy': old_entropy.to('cpu')
            },
            meta_info={
                'temperature': self.config.rollout.temperature,
                'old_log_prob_metrics': old_log_prob_metrcis,
            }
        )
        data = data.to('cpu')
        del data

        if self.config.actor.reuse_router_logits:
            with Timer(name='save_router_logits', logger=None) as timer:
                if self.config.actor.get('old_router_tmp_path', None) is None:
                    tmp_path = 'CPU memory'
                    self.past_router_logits = output_router_logits.cpu()
                else:
                    dp_rank = mpu.get_data_parallel_rank()
                    tp_rank = mpu.get_tensor_model_parallel_rank()
                    pp_rank = mpu.get_pipeline_model_parallel_rank()
                    tmp_path = os.path.join(self.config.actor.old_router_tmp_path, f'{dp_rank}_{tp_rank}_{pp_rank}_router_logits_output.pkl')
                    torch.save(output_router_logits.cpu(), open(tmp_path, 'wb'))
            save_time = timer.last
            log_rank0(f'TONGYI: Saving past_router_logits to {tmp_path}, takes {save_time} seconds', logger=logger)

        if self.config.actor.reuse_selected_experts:
            with Timer(name='save_selected_experts', logger=None) as timer:
                if self.config.actor.get('old_router_tmp_path', None) is None:
                    tmp_path = 'CPU memory'
                    self.past_selected_experts = output_selected_experts.cpu()
                else:
                    dp_rank = mpu.get_data_parallel_rank()
                    tp_rank = mpu.get_tensor_model_parallel_rank()
                    pp_rank = mpu.get_pipeline_model_parallel_rank()
                    tmp_path = os.path.join(self.config.actor.old_router_tmp_path, f'{dp_rank}_{tp_rank}_{pp_rank}_selected_experts_output.pkl')
                    torch.save(output_selected_experts.cpu(), open(tmp_path, 'wb'))
            save_time = timer.last
            log_rank0(f'TONGYI: Saving past_selected_experts to {tmp_path}, takes {save_time} seconds', logger=logger)

        if self._is_offload_param:
            with Timer(name='offload_compute_log_prob', logger=None) as offload_timer:
                self._offload(
                    self.memory_manager,
                    self._is_offload_param,
                    False,
                    False,
                    'after recompute log prob'
                )
            offload_elapsed = offload_timer.last
            output.meta_info['old_log_prob_metrics'].update({
                'timing_s/old_log_prob/mem_onload': onload_elapsed,
                'timing_s/old_log_prob/mem_offload': offload_elapsed
            })
        else:
            # clear kv cache
            torch.cuda.empty_cache()
            log_gpu_memory_usage('After recompute log prob', logger=logger)
        
        if self.config.actor.enable_expandable_segments:
            torch.cuda.memory._set_allocator_settings("expandable_segments:False")

        # in order to align traj slicing with the original logic (on-policy/off-policy)
        self.config.actor.ppo_mini_batch_size = self.config.actor.ppo_mini_batch_size // expand_ratio
        logger.info(f"TONGYI: after compute log prob, set the mini batch back to {self.config.actor.ppo_mini_batch_size}")

        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, checkpoint_path, hdfs_path=None, del_local_after_load=True):
        if self._is_offload:
            self._onload(
                self.memory_manager,
                onload_param=self._is_offload_param,
                onload_grad=self._is_offload_grad,
                onload_optimizer=self._is_offload_optimizer,
                message='before load checkpoint'
            )

        self.checkpoint_manager.load_checkpoint(local_path=checkpoint_path,
                                                  hdfs_path=hdfs_path,
                                                  del_local_after_load=del_local_after_load)

        if self._is_offload:
            self._offload(
                self.memory_manager,
                self._is_offload_param,
                self._is_offload_grad,
                self._is_offload_optimizer,
                'after load checkpoint'
            )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_pretrained_model(self, checkpoint_path, del_local_after_load=True):
        pass

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(
        self,
        checkpoint_path,
        hdfs_path=None,
        global_step=0,
        remove_previous_ckpt=False,
        do_finalize=True
    ):
        if self._is_offload:
            self._onload(
                self.memory_manager,
                onload_param=self._is_offload_param,
                onload_grad=self._is_offload_grad,
                onload_optimizer=self._is_offload_optimizer,
                release_primary_store=self._release_primary_store_on_checkpointing,
                message='before save checkpoint'
            )

        self.checkpoint_manager.save_checkpoint(
            local_path=checkpoint_path,
            hdfs_path=hdfs_path,
            global_step=global_step,
            remove_previous_ckpt=remove_previous_ckpt,
            do_finalize=do_finalize,
        )
        torch.distributed.barrier()

        if self._is_offload:
            self._offload(
                self.memory_manager,
                self._is_offload_param,
                self._is_offload_grad,
                self._is_offload_optimizer,
                'after save checkpoint',
            )
            gc.collect() # this is necessary.

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def get_rollout_address(self):
        assert self.config.rollout.name in ['vllm_server', 'sglang_server'], \
            "get_rollout_address requires config.rollout.name in ['vllm_server', 'sglang_server']"
        return self.rollout.base_url

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def wakeup_worker(self):
        """Wakeup worker before rollout."""
        assert self._is_rollout

        if self._is_offload_param:
            self._onload(
                self.memory_manager,
                onload_param=self._is_offload_param,
                onload_grad=False,
                onload_optimizer=False,
                message='before entering sharding manager'
            )

        self.sharding_manager.__enter__()

        log_gpu_memory_usage('(Rollout service) After entering sharding manager', logger=logger)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def sleep_worker(self):
        """Sleep worker after rollout."""
        log_gpu_memory_usage('(Rollout service) After rollout generation', logger=logger)

        self.sharding_manager.__exit__(*sys.exc_info())

        # clear kv cache
        torch.cuda.empty_cache()
        log_gpu_memory_usage('After generate_sequences', logger=logger)


class CriticWorker(MegatronWorker):

    def __init__(self, config):
        super().__init__()
        self.config = config

        # NOTE(sgm): We utilize colocate WorkerGroup by default.
        # As a result, Workers for different model share the same process.
        # Therefore, we only require one distribute initialization.
        # To utilize different parallel startegy in different models:
        # 1, users should disable WorkerDict; 2.assign different ResourcePool to different models,
        # 3. and apply the following patch in ray==2.10, https://github.com/ray-project/ray/pull/44385
        if not torch.distributed.is_initialized():
            rank = int(os.environ['LOCAL_RANK'])
            torch.distributed.init_process_group(backend="nccl")
            torch.cuda.set_device(rank)

            if self.config.megatron.sequence_parallel:
                os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
            mpu.initialize_model_parallel(
                tensor_model_parallel_size=self.config.megatron.tensor_model_parallel_size,
                pipeline_model_parallel_size=self.config.megatron.pipeline_model_parallel_size,
                virtual_pipeline_model_parallel_size=self.config.megatron.virtual_pipeline_model_parallel_size,
                expert_model_parallel_size=self.config.megatron.expert_model_parallel_size,
                expert_tensor_parallel_size=1, # we should set this to 1 for enabling flashmoe's hyper expert parallel
                pipeline_model_parallel_split_rank=None,
                use_sharp=False,
                context_parallel_size=1,
                nccl_communicator_config_path=None,
            )

        set_random_seed(seed=self.config.megatron.seed)

        # normalize config
        self.config.ppo_mini_batch_size *= self.config.rollout_n
        self.config.ppo_mini_batch_size //= mpu.get_data_parallel_world_size()
        if self.config.get('ppo_micro_batch_size', None):
            self.config.ppo_micro_batch_size //= mpu.get_data_parallel_world_size()
            self.config.ppo_micro_batch_size_per_gpu = self.config.ppo_micro_batch_size

        if self.config.optim.lr_warmup_fraction is not None:
            assert self.config.optim.lr_warmup_iters == 0, (
                'can only specify one of lr_warmup_fraction and lr_warmup_iters'
            )
        if self.config.optim.weight_decay_incr_style == 'constant':
            assert self.config.optim.start_weight_decay is None
            assert self.config.optim.end_weight_decay is None
            if not self.config.model.use_gptmodel or not self.config.model.enable_get_args:
                self.config.optim.start_weight_decay = self.config.optim.weight_decay
                self.config.optim.end_weight_decay = self.config.optim.weight_decay
        else:
            assert self.config.optim.start_weight_decay is not None
            assert self.config.optim.end_weight_decay is not None

        # TODO(sgm): support critic model offload
        self._is_offload_param = self.config.megatron.get('param_offload', False)
        self._is_offload_grad = self.config.megatron.get('grad_offload', False)
        self._is_offload_optimizer = self.config.megatron.get('optimizer_offload', False)
        self._is_offload = self._is_offload_param or self._is_offload_grad or self._is_offload_optimizer

    def _offload(
        self,
        offload_param=False,
        offload_grad=False,
        offload_optimizer=False,
        message="",
    ):
        log_gpu_memory_usage('Critic offloading ' + message, logger=logger)

        if offload_grad:
            self.memory_manager.free_grad_buffers()
        if offload_optimizer:
            self.memory_manager.offload_megatron_optimizer()
        if offload_param:
            self.memory_manager.offload_weights()

        torch.cuda.empty_cache()
        log_gpu_memory_usage('Critic offloaded ' + message, logger=logger)


    def _onload(
        self,
        onload_param=False,
        onload_grad=False,
        onload_optimizer=False,
        release_primary_store=False,
        message="",
    ):
        log_gpu_memory_usage('Critic onloading ' + message, logger=logger)

        if onload_param:
            self.memory_manager.onload_weights(release_primary_store=release_primary_store)
        if onload_grad:
            self.memory_manager.build_grad_buffers()
        if onload_optimizer:
            self.memory_manager.load_megatron_optimizer(torch.cuda.current_device(), release_primary_store=release_primary_store)

        torch.cuda.empty_cache()
        log_gpu_memory_usage('Critic onloaded ' + message, logger=logger)

    def _build_critic_model_optimizer(self,
                                      model_path, optim_config,
                                      override_model_config,
                                      enable_gradient_checkpointing=False,
                                      megatron_config: ModelParallelConfig=None # only for verl legacy
                                      ):
        from megatron.core.models.gpt.gpt_model import ModelType
        from verl.utils.model import print_model_size, update_model_config
        from verl.utils.megatron.optimizer import get_megatron_optimizer
        from verl.utils.megatron_utils import get_model, init_megatron_optim_config, init_model_parallel_config, convert_config
        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

        # Step 1: initialize the tokenizer
        if self.config.model.load_from in ['verl', 'dist_ckpt']:
            self.local_path = copy_to_local(self.config.model.hf_config)
        else:
            self.local_path = copy_to_local(model_path)
        self.tokenizer = hf_tokenizer(self.local_path)
        self._init_hf_config_and_tf_config(self.local_path, self.dtype, override_model_config)

        def megatron_critic_model_provider(pre_process, post_process):
            from verl.models.mcore import init_mcore_model

            parallel_model = init_mcore_model(self.tf_config, self.hf_config, pre_process, post_process, share_embeddings_and_output_weights=False, value=True, freeze_moe_router=override_model_config.get("moe_config", {}).get("freeze_moe_router", False))
            parallel_model.cuda()
            return parallel_model

        # Step 3: initialize the megatron model
        critic_module = get_model(model_provider_func=megatron_critic_model_provider,
                                  model_type=ModelType.encoder_or_decoder,
                                  wrap_with_ddp=True,
                                  use_distributed_optimizer=self.config.megatron.use_distributed_optimizer)
        # note that here critic_module will be a list to be compatible with the construction of interleaved pp (vpp).
        # but here, we do not use pp (vpp) yet. For simplicity, we remove the list
        # critic_module = nn.ModuleList(critic_module)

        if self.config.load_weight:
            t0 = time.time()
            if self.config.model.load_from == 'dist_ckpt':
                load_mcore_dist_weights(critic_module,
                                        self.config.model.path,
                                        is_value_model=True)
            elif self.config.model.load_from == 'huggingface':
                load_megatron_gptmodel_weights(self.config,
                                            self.hf_config,
                                            critic_module,
                                            params_dtype=self.dtype,
                                            is_value_model=True,
                                            tf_config=self.tf_config)
            else:
                raise NotImplementedError("GPTModel only supports load from dist_ckpt or huggingface.")

            t1 = time.time()
            if torch.distributed.get_rank() == 0:
                print(f'critic load_weight time: {t1 - t0}')
        if self.rank == 0:
            print_model_size(critic_module[0])

        # TODO: add more optimizer args into config
        optim_config = init_megatron_optim_config(optim_config)
        critic_optimizer = get_megatron_optimizer(model=critic_module, config=optim_config)
        if self.config.model.use_gptmodel and self.config.model.enable_get_args:
            from megatron.training.training import get_optimizer_param_scheduler
            critic_opt_param_scheduler = get_optimizer_param_scheduler(critic_optimizer)
        else:
            from verl.utils.megatron.optimizer import get_optimizer_param_scheduler
            critic_opt_param_scheduler = get_optimizer_param_scheduler(critic_optimizer, self.config)
        torch.cuda.empty_cache()
        return critic_module, critic_optimizer, critic_opt_param_scheduler, self.hf_config, optim_config

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        # create critic
        from omegaconf import OmegaConf
        from verl.utils.torch_dtypes import PrecisionType

        if self.config.model.get('external_lib', None) is not None:
            # This is used to import external_lib into the huggingface systems
            import importlib
            importlib.import_module(self.config.model.external_lib)
        override_model_config = OmegaConf.to_container(self.config.model.get('override_config', OmegaConf.create()))
        self.param_dtype = torch.bfloat16
        self.dtype = PrecisionType.to_dtype(self.param_dtype)

        megatron_config = OmegaConf.create({
            'sequence_parallel': self.config.megatron.get('sequence_parallel', True),
            'param_dtype': PrecisionType.to_str(self.param_dtype),
            'tensor_model_parallel_size': mpu.get_tensor_model_parallel_world_size(),
            'expert_model_parallel_size': mpu.get_expert_model_parallel_world_size(),
            'context_parallel_size': mpu.get_context_parallel_world_size(),
            'pipeline_model_parallel_rank': mpu.get_pipeline_model_parallel_rank(),
            'pipeline_model_parallel_size': mpu.get_pipeline_model_parallel_world_size(),
            'virtual_pipeline_model_parallel_rank': mpu.get_virtual_pipeline_model_parallel_rank(),
            'virtual_pipeline_model_parallel_size': mpu.get_virtual_pipeline_model_parallel_world_size()
        })

        megatron_config = init_model_parallel_config(megatron_config)
        megatron_config.enable_gradient_checkpointing = getattr(self.config.model, 'enable_gradient_checkpointing', False)
        megatron_config.recompute_num_layers = getattr(self.config.model, 'recompute_num_layers', None)
        megatron_config.moe_layer_recompute = getattr(self.config.model, 'moe_layer_recompute', False)
        if megatron_config.enable_gradient_checkpointing:
            if megatron_config.recompute_num_layers is None and megatron_config.moe_layer_recompute is False:
                megatron_config.recompute_num_layers = 1
                print(f'[DEPRECATED]: default recompute_num_layers to 1 for compatibility. the recompute_num_layers will be default to None in the future!')
            elif megatron_config.recompute_num_layers and megatron_config.moe_layer_recompute:
                raise ValueError(
                    "When enable_gradient_checkpointing == True, setting both recompute_num_layers and moe_layer_recompute "
                    "would result in multiple recomputations over moe layers, please disable one of them."
                )

        self.critic_module, self.critic_optimizer, self.critic_opt_param_scheduler, \
        self.critic_model_config, critic_optimizer_config = self._build_critic_model_optimizer(
            model_path=self.config.model.path,
            optim_config=self.config.optim,
            override_model_config=override_model_config)

        self.critic = MegatronPPOCritic(config=self.config,
                                        model_config=self.critic_model_config,
                                        hf_config=self.hf_config,
                                        tf_config=self.tf_config,
                                        critic_module=self.critic_module,
                                        critic_optimizer=self.critic_optimizer,
                                        critic_optimizer_config=critic_optimizer_config,
                                        critic_opt_param_scheduler=self.critic_opt_param_scheduler)
        self.flops_counter = FlopsCounter(self.critic_model_config)

        if self._is_offload:
            self.memory_manager = MegatronTrainerMemoryManager(
                self.critic_module,
                self.critic_optimizer,
                self.config.megatron.use_distributed_optimizer,
                self.config.megatron.accumulate_allreduce_grads_in_fp32,
                self.param_dtype,
                self.config.megatron.bucket_size_mb_in_memory_manager,
            )
            self._offload(
                    self._is_offload_param,
                    self._is_offload_grad,
                    self._is_offload_optimizer,
                    'during init model',
                )

        os.environ["NCCL_CUMEM_ENABLE"] = "0"
        if self.config.megatron.sequence_parallel:
            os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
        self.checkpoint_manager = MegatronCheckpointManager(
            config=self.config,
            model_config=self.critic_model_config,
            role='critic',
            model=self.critic_module,
            arch=self.architectures[0],
            hf_config=self.hf_config,
            param_dtype=self.param_dtype,
            share_embeddings_and_output_weights=False,
            tokenizer=self.tokenizer,
            optimizer=self.critic_optimizer,
            use_distributed_optimizer=self.config.megatron.use_distributed_optimizer,
            opt_param_scheduler=self.critic_opt_param_scheduler,
            checkpoint_config=self.config.checkpoint,
        )


    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def maybe_finalize_async_save(self, async_save: bool = False, blocking: bool = False):
        """ Finalizes active async save calls.

        Args:
            async_save (bool, optional): whether to use async ckpt save.
            blocking (bool, optional): if True, will wait until all active requests
                are done. Otherwise, finalizes only the async request that already
                finished. Defaults to False.
        """
        if not async_save:
            return
        if blocking and self._async_calls_queue.get_num_unfinalized_calls() > 0:
            print('Unfinalized async checkpoint saves. Finalizing them synchronously now.')
        self.checkpoint_manager._async_calls_queue.maybe_finalize_async_calls(blocking)

    @register(dispatch_mode=Dispatch.MEGATRON_COMPUTE_PROTO)
    def compute_values(self, data: DataProto):
        if self._is_offload_param:
            self._onload(
                onload_param=self._is_offload_param,
                onload_grad=False,
                onload_optimizer=False,
                message='before compute values'
            )
        data = data.to("cuda")
        data.meta_info['mini_batch_size'] = self.config.ppo_mini_batch_size
        data.meta_info['micro_batch_size'] = self.config.ppo_micro_batch_size_per_gpu
        data.meta_info['max_token_len'] = self.config.ppo_max_token_len_per_gpu
        data.meta_info['use_dynamic_bsz'] = self.config.use_dynamic_bsz
        values = self.critic.compute_values(data=data)
        output = DataProto.from_dict(tensors={"values": values})
        output = output.to("cpu")
        if self._is_offload_param:
            self._offload(
                self._is_offload_param,
                False,
                False,
                'after compute values'
            )
        else:
            torch.cuda.empty_cache()
            log_gpu_memory_usage('After compute values', logger=logger)
        return output

    @register(dispatch_mode=Dispatch.MEGATRON_COMPUTE_PROTO)
    def update_critic(self, data: DataProto):
        if self._is_offload:
            with Timer(name='onload_update_critic', logger=None) as onload_timer:
                self._onload(
                    onload_param=self._is_offload_param,
                    onload_grad=self._is_offload_grad,
                    onload_optimizer=self._is_offload_optimizer,
                    message='before update critic'
                )
        else:
            log_gpu_memory_usage('Before update critic', logger=logger)
        data = data.to('cuda')
        data.meta_info['mini_batch_size'] = self.config.ppo_mini_batch_size
        data.meta_info['micro_batch_size'] = self.config.ppo_micro_batch_size_per_gpu
        data.meta_info['max_token_len'] = self.config.ppo_max_token_len_per_gpu
        data.meta_info['use_dynamic_bsz'] = self.config.use_dynamic_bsz

        dataloader = self.critic.make_minibatch_iterator(data)
        with Timer(name='update_critic', logger=None) as timer:
            metrics = self.critic.update_critic(dataloader=dataloader)
        delta_time = timer.last
        global_num_tokens = data.meta_info['global_token_num']
        estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
        metrics['perf/mfu/critic'] = estimated_flops * self.config.ppo_epochs / promised_flops / self.world_size
        output = DataProto(batch=None, meta_info={'metrics': metrics})

        output = output.to('cpu')

        if self._is_offload:
            with Timer(name='offload_update_critic', logger=None) as offload_timer:
                self._offload(
                    self._is_offload_param,
                    self._is_offload_grad,
                    self._is_offload_optimizer,
                    'after update critic'
                )
        else:
            log_gpu_memory_usage('After update critic', logger=logger)
            torch.cuda.empty_cache()
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, checkpoint_path, hdfs_path=None, del_local_after_load=True):
        if self._is_offload:
            self._onload(
                onload_param=self._is_offload_param,
                onload_grad=self._is_offload_grad,
                onload_optimizer=self._is_offload_optimizer,
                message='before load checkpoint'
            )
        self.checkpoint_manager.load_checkpoint(local_path=checkpoint_path,
                                                  hdfs_path=hdfs_path,
                                                  del_local_after_load=del_local_after_load)
        if self._is_offload:
            self._offload(
                self._is_offload_param,
                self._is_offload_grad,
                self._is_offload_optimizer,
                'after load checkpoint'
            )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(
        self,
        checkpoint_path,
        hdfs_path=None,
        global_step=0,
        remove_previous_ckpt=False,
        do_finalize=True
    ):
        if self._is_offload:
            self._onload(
                onload_param=self._is_offload_param,
                onload_grad=self._is_offload_grad,
                onload_optimizer=self._is_offload_optimizer,
                release_primary_store=self._release_primary_store_on_checkpointing,
                message='before save checkpoint'
            )
        self.checkpoint_manager.save_checkpoint(
            local_path=checkpoint_path,
            hdfs_path=hdfs_path,
            global_step=global_step,
            remove_previous_ckpt=remove_previous_ckpt,
            do_finalize=do_finalize,
        )
        if self._is_offload:
            self._offload(
                self._is_offload_param,
                self._is_offload_grad,
                self._is_offload_optimizer,
                'after save checkpoint',
            )
            gc.collect() # this is necessary.

class RewardModelWorker(MegatronWorker):
    """
    Note that we only implement the reward model that is subclass of AutoModelForSequenceClassification.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # NOTE(sgm): We utilize colocate WorkerGroup by default.
        # As a result, Workers for different model share the same process.
        # Therefore, we only require one distribute initialization.
        # To utilize different parallel startegy in different models:
        # 1, users should disable WorkerDict; 2.assign different ResourcePool to different models,
        # 3. and apply the following patch in ray==2.10, https://github.com/ray-project/ray/pull/44385
        if not torch.distributed.is_initialized():
            rank = int(os.environ['LOCAL_RANK'])
            torch.distributed.init_process_group(backend="nccl")
            torch.cuda.set_device(rank)

            if self.config.megatron.sequence_parallel:
                os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
            mpu.initialize_model_parallel(
                tensor_model_parallel_size=self.config.megatron.tensor_model_parallel_size,
                pipeline_model_parallel_size=self.config.megatron.pipeline_model_parallel_size,
                virtual_pipeline_model_parallel_size=self.config.megatron.virtual_pipeline_model_parallel_size,
                pipeline_model_parallel_split_rank=None,
                use_sharp=False,
                context_parallel_size=1,
                expert_model_parallel_size=self.config.megatron.expert_model_parallel_size,
                expert_tensor_parallel_size=self.config.megatron.expert_tensor_parallel_size,
                nccl_communicator_config_path=None,
            )

        set_random_seed(seed=self.config.megatron.seed)

        # normalize config
        if self.config.micro_batch_size is not None:
            self.config.micro_batch_size //= mpu.get_data_parallel_world_size()
            self.config.micro_batch_size_per_gpu = self.config.micro_batch_size

    def _build_rm_model(self, model_path, override_model_config):
        from megatron.core.models.gpt.gpt_model import ModelType
        from verl.utils.model import print_model_size
        from verl.utils.megatron.optimizer import get_megatron_optimizer
        from verl.utils.megatron_utils import get_model, init_megatron_optim_config

        self._init_hf_config_and_tf_config(model_path, self.dtype, override_model_config)

        def megatron_rm_model_provider(pre_process, post_process):
            from verl.models.mcore import init_mcore_model
            parallel_model = init_mcore_model(self.tf_config,
                                              self.hf_config,
                                              pre_process,
                                              post_process,
                                              share_embeddings_and_output_weights=False,
                                              value=True)
            parallel_model.cuda()
            return parallel_model

        # Step 3: initialize the megatron model
        reward_model = get_model(model_provider_func=megatron_rm_model_provider,
                                 model_type=ModelType.encoder_or_decoder,
                                 wrap_with_ddp=False,
                                 use_distributed_optimizer=self.config.reward_model.use_distributed_optimizer)
        # note that here critic_module will be a list to be compatible with the construction of interleaved pp (vpp).
        # but here, we do not use pp (vpp) yet. For simplicity, we remove the list
        # reward_model = nn.ModuleList(reward_model)

        if self.config.load_weight:
            if self.config.megatron.use_dist_checkpointing:
                # NOTE(stcy): critic load which ckpt?
                load_mcore_dist_weights(reward_model, self.config.model.path, is_value_model=True)
            else:
                load_megatron_gptmodel_weights(self.config,
                                               self.hf_config,
                                               reward_model,
                                               params_dtype=self.dtype,
                                               is_value_model=True)

        # TODO: add more optimizer args into config
        torch.cuda.empty_cache()
        return reward_model, self.hf_config

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        # create critic
        from omegaconf import OmegaConf
        from verl.utils.torch_dtypes import PrecisionType

        if self.config.model.get('external_lib', None) is not None:
            # This is used to import external_lib into the huggingface systems
            import importlib
            importlib.import_module(self.config.model.external_lib)
        override_model_config = OmegaConf.to_container(self.config.model.get('override_config', OmegaConf.create()))

        sft_tokenizer_local_path = copy_to_local(self.config.model.input_tokenizer)
        sft_tokenizer = hf_tokenizer(sft_tokenizer_local_path)
        rm_tokenizer_path = self.config.model.get('rm_tokenizer', None)
        rm_tokenizer = None
        if rm_tokenizer_path is not None:
            rm_tokenizer_local_path = copy_to_local(rm_tokenizer_path)
            rm_tokenizer = hf_tokenizer(rm_tokenizer_local_path)

        self.param_dtype = torch.bfloat16

        megatron_config = OmegaConf.create({
            'sequence_parallel': self.config.megatron.get('sequence_parallel', True),
            'param_dtype': PrecisionType.to_str(self.param_dtype),
            'tensor_model_parallel_size': mpu.get_tensor_model_parallel_world_size(),
            'expert_model_parallel_size': mpu.get_expert_model_parallel_world_size(),
            'context_parallel_size': mpu.get_context_parallel_world_size(),
            'pipeline_model_parallel_rank': mpu.get_pipeline_model_parallel_rank(),
            'pipeline_model_parallel_size': mpu.get_pipeline_model_parallel_world_size(),
            'virtual_pipeline_model_parallel_rank': mpu.get_virtual_pipeline_model_parallel_rank(),
            'virtual_pipeline_model_parallel_size': mpu.get_virtual_pipeline_model_parallel_world_size()
        })

        megatron_config = init_model_parallel_config(megatron_config)

        reward_model_module, reward_model_config = self._build_rm_model(
            model_path=self.config.model.path,
            override_model_config=override_model_config,
        )
        # FIXME(sgm): reward model param offload is implemented in MegatronRewardModel
        # should be implemented in workers
        self.rm = MegatronRewardModel(config=self.config,
                                      reward_model_module=reward_model_module,
                                      model_config=reward_model_config,
                                      hf_config=self.hf_config,
                                      tf_config=self.tf_config,
                                      sft_tokenizer=sft_tokenizer,
                                      rm_tokenizer=rm_tokenizer)

    # TODO: reward model use itself tokenizer instead of sft tokenizer
    # the input_ids, responses, attention_mask and position_ids may be different!
    @register(dispatch_mode=Dispatch.MEGATRON_COMPUTE_PROTO)
    def compute_rm_score(self, data: DataProto):
        data.batch = data.batch.cuda()
        output = self.rm.compute_reward(data)
        output = output.to('cpu')
        return output
