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
Megatron Actor.
In megatron actor, the differences are:
1. We only make minibatch

Note that our model doesn't have to be `MegatronModule` because we don't share embedding in the last layer
"""

import itertools
from functools import partial
from packaging.version import Version
from typing import Iterable, Dict, List, Tuple
from pprint import pprint
import torch
from torch import nn
import torch.distributed
from megatron.core.optimizer import OptimizerConfig
from megatron.core import parallel_state as mpu
from megatron.core import ModelParallelConfig
from megatron.core import tensor_parallel
from verl.utils.megatron_utils import get_model_config

from megatron.core.distributed import finalize_model_grads
# from megatron.core.optimizer import DistributedOptimizer

from megatron.core.optimizer import DistributedOptimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

from omegaconf import OmegaConf
from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input, rearrange
from verl.utils.megatron.tensor_parallel import vocab_parallel_compute_entropy_loss, vocab_parallel_log_probs_from_logits, vocab_parallel_entropy
from verl.utils.megatron.pipeline_parallel import make_batch_generator
from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.ray_trainer import AdvantageEstimator
from verl.workers.actor import BasePPOActor
from verl.utils.py_functional import append_to_dict, check_task_metrics
from verl.utils.torch_functional import logprobs_from_logits, broadcast_dict_tensor, split_dict_tensor_into_batches, masked_mean
from verl.utils.seqlen_balancing import rearrange_micro_batches, get_reverse_idx, log_seqlen_unbalance
from verl.utils.distribution_metrics import dp_reduce_mean_for_val
from verl.utils.pr_utils import calculate_optimal_mini_batch_size
import os
import gc
import logging
logger = logging.getLogger(__file__)
logger.setLevel(os.getenv('VERL_PPO_LOGGING_LEVEL', 'WARN'))

__all__ = ['MegatronPPOActor']


class MegatronPPOActor(BasePPOActor):

    def __init__(self, config, model_config, hf_config, tf_config, megatron_config, actor_module: nn.ModuleList,
                 actor_optimizer: DistributedOptimizer, actor_optimizer_config: OptimizerConfig,actor_opt_param_scheduler: OptimizerParamScheduler, 
                 use_gptmodel: bool, enable_get_args: bool, tokenizer=None, is_omni_model=False, is_visual_model=False):
        """MeagtronPPOActor class. This class implements the simple PPO logics when the model is built with Megatron.

        Args:
            config (OmegaConf): the basic config that contains the hyper-parameters of PPO Actor. It must contain

                ``ppo_micro_batch_size_per_gpu``: micro batch size when updating ppo.

                ``ppo_mini_batch_size``: minibatch size when updating ppo using the batch data.

                ``ppo_epochs``: number of epochs to update the actor using the batch data.

                ``shuffle``: whether to shuffle the data after each ppo epoch.

                ``clip_ratio``: clip ratio of the ppo algorithm. See https://arxiv.org/abs/1707.06347.

                ``entropy_coeff``: entropy coefficient of the PPO loss. See https://arxiv.org/abs/1707.06347.
            model_config (OmegaConf): model configuration. It must contains ``model_config.vocab_size`` and
                ``model_config.hidden_size``
            hf_config (PretrainedConfig): huggingface config
            tf_config (TransformerConfig): mcore transformer config
            actor_module (nn.ModuleList): actor module is a ModuleList that contains a list of nn.Module in this pp stage.
                each nn.Module in this rank holds a vpp module chunk. See https://arxiv.org/pdf/2104.04473.pdf for more details.
                The actor module has some constraints to follow in order to use the updating logics implemented here

                1. It must implement unpad_input before any computation and pad_input after all the computation. Remove padding is an
                optimization that removes the padding tokens. See unpad_input and pad_input function in flash-attn
                (https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/bert_padding.py).

                2. Each pp stage must return the hidden state with the same shape [total_nnz, 1, hidden_size],
                where total_nnz is the number of valid tokens in this batch. If sequence parallel is enabled, the size
                of the hidden state is [total_nnz // tp, 1, hidden_size].
            actor_optimizer (DistributedOptimizer): currently, we only support DistributedOptimizer in Megatron. It implements
                zero1 optimizer that shards the optimizer state across dp ranks.
            actor_opt_param_scheduler (OptimizerParamScheduler): optimizer parameter scheduler in Megatron.

        >>> from megatron.training import get_model
        >>> from megatron.optimizer import get_megatron_optimizer
        >>> actor_module = get_model(megatron_actor_model_provider, wrap_with_ddp=True)
        >>> actor_module = nn.ModuleList(actor_module)
        >>> actor_optimizer = get_megatron_optimizer(actor_module)
        >>> actor = MegatronPPOActor(config=config,
        >>>                          model_config=actor_model_config,
        >>>                          hf_config=hf_config,
        >>>                          tf_config=tf_config,
        >>>                          actor_module=actor_module,
        >>>                          actor_optimizer=actor_optimizer,
        >>>                          actor_opt_param_scheduler=self.actor_opt_param_scheduler)
        """
        super().__init__(config)
        self._validate_config(config)
        self.model_config = model_config
        self.hf_config = hf_config
        self.tf_config = tf_config
        self.megatron_config = megatron_config
        self.actor_module = actor_module
        self.actor_optimizer: DistributedOptimizer = actor_optimizer
        self.actor_optimizer_config = actor_optimizer_config
        self.actor_opt_param_scheduler: OptimizerParamScheduler = actor_opt_param_scheduler
        self.use_gptmodel = use_gptmodel
        self.is_omni_model = is_omni_model
        self.is_visual_model = is_visual_model
        if self.is_omni_model or self.is_visual_model:
            self.image_modality_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
            self.audio_modality_token_id = tokenizer.convert_tokens_to_ids("<|audio_pad|>")
        self.enable_get_args = enable_get_args

        if self.use_gptmodel:
            sequence_parallel = self.tf_config.sequence_parallel
        else:
            sequence_parallel = self.megatron_config.sequence_parallel

        self.optimizer_step_args = OmegaConf.create({
            'skip_grad': None,
            'overlap_dp_param_comm': False,
            'overlap_dp_grad_comm': False,
            'gradient_accumulation_steps': 1,
            'sequence_parallel': sequence_parallel,
            'DDP_impl': 'local',
            'layernorm_allreduce_bucket_threshold': 0,
            'pipeline_model_parallel_split_rank': None,
            'reduce_grads_use_alltoall': False
        })
        self.kl_loss = nn.KLDivLoss(reduction="none", log_target=True)

        self.manual_gc = config.get("manual_gc", False)
        if self.manual_gc:
            # disable gc collect, only manually trigger
            gc.disable()
        config = get_model_config(self.actor_module[0])
        if torch.distributed.get_rank() == 0:
            # print transoformerconfig on rank 0
            pprint(config)
        config.finalize_model_grads_func = finalize_model_grads
        if self.tf_config and self.tf_config.timers:
            self.timers_to_log = [
                'forward-backward',
            ]

        if self.config.get("use_true_token_loss"):
            assert not self.config.get("use_sample_avg_loss") and not self.config.get("use_unbiased_loss")


    def _validate_config(self, config) -> None:
        """Validate config options not implemented for Megatron backend"""
        assert config.get('ulysses_sequence_parallel_size', 1) == 1
        if config.get('shuffle', False):
            assert config.data_loader_seed is not None, f'If shuffle dataloader, seed must be manually set'
        if config.megatron.tensor_model_parallel_size == 1:
            print(f'[Warining] Because actor tp size == 1, set sp to False')
            config.megatron.sequence_parallel = False
        self.config = config

    def compute_log_prob(self, data: DataProto) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            DataProto: torch.Tensor: the log_prob tensor
        """
        for model in self.actor_module:
            model.eval()

        data.batch = data.batch.contiguous()
        output_router_logits = data.meta_info.get('output_router_logits', False)
        output_selected_experts = data.meta_info.get('output_selected_experts', False)
        temperature = data.meta_info['temperature']
        adv_estimator = data.meta_info['adv_estimator']

        def compute_logprobs_entropy_fn_gptmodel(output, data):
            response = data["responses"]
            response_length = response.size(1)
            log_probs = output["log_probs"][:, -response_length - 1 : -1].squeeze(-1).contiguous()
            entropy = output["entropy"][:, -response_length - 1 : -1].squeeze(-1).contiguous()
            return {"log_probs": log_probs, "entropy": entropy}
        
        def compute_logprobs_entropy_fn_verl_model(output, data, rmpad_data=None):
            input_ids = data['input_ids']
            responses = data['responses']
            batch_size, seqlen = input_ids.shape
            response_length = responses.size(1)

            logits_rmpad = output['logits'] # (total_nnz, 1, vocab_size//tp)
            labels_rmpad = rmpad_data['labels'] # (total_nnz, 1)
            indices = rmpad_data['indices']
            cu_seqlens = rmpad_data['cu_seqlens']
            
            logits_rmpad.div_(temperature)

            if adv_estimator == AdvantageEstimator.GRPO_OVERTHINKING:
                # compute entropy. Note that the entropy must be computed before the
                # log_probs are computed because vocab_parallel_log_probs_from_logits modifies
                # the logits in place.
                entropy_rmpad = vocab_parallel_entropy(logits_rmpad)
            
                # NOTE(gh): calculate old log_probs in rmpad mode, to avoid oom
                # calculate old log_probs
                log_probs_rmpad = vocab_parallel_log_probs_from_logits(logits_rmpad, labels_rmpad) # (total_nnz, 1)
                # pad back: (total_nnz, 1) -> (bsz, seqlen, 1)
                entropy = pad_input(hidden_states=entropy_rmpad, indices=indices, batch=batch_size, seqlen=seqlen)
                log_probs = pad_input(hidden_states=log_probs_rmpad, indices=indices, batch=batch_size, seqlen=seqlen)
                
                # only return response part: (bsz, seqlen, 1) -> (bsz, response_length)
                log_probs = log_probs[:, -response_length - 1: -1].squeeze(-1).contiguous()  # (bsz, response_length)
                entropy = entropy[:, -response_length - 1: -1].squeeze(-1).contiguous()
                
            else:
                log_probs_rmpad = vocab_parallel_log_probs_from_logits(logits_rmpad, labels_rmpad)
                log_probs = pad_input(hidden_states=log_probs_rmpad, indices=indices, batch=batch_size, seqlen=seqlen)
                log_probs = log_probs[:, -response_length - 1: -1].squeeze(-1).contiguous()  # (bsz, response_length)
                entropy = torch.zeros_like(log_probs)

            # print("entropy in compute_log_prob: ", entropy)

            return {'log_probs': log_probs, "entropy": entropy}

        if self.use_gptmodel:
            compute_logprobs_entropy_fn = compute_logprobs_entropy_fn_gptmodel
        else:
            compute_logprobs_entropy_fn = compute_logprobs_entropy_fn_verl_model

        if data.meta_info.get('partial_rollout', False):
            mini_batch_size = calculate_optimal_mini_batch_size(
                total_batch_size=data.batch.batch_size[0],
                target_mini_batch_size=data.meta_info['mini_batch_size'],
                train_num_batches=data.meta_info['num_minibatchs'],
                auto_fix_minibatchsize=data.meta_info['auto_fix_minibatchsize'],
            )
        else:
            mini_batch_size = data.meta_info['mini_batch_size']
        dataloader = data.make_iterator(mini_batch_size=mini_batch_size, epochs=1) # no shuffle

        def register_moe_route_hooks(model: nn.Module):
            from megatron.core.transformer.moe.flashmoe_router import FlashMoETopKRouter, capture_route_hook
            handles = []
            is_registered = False
            for m in model.modules():
                if isinstance(m, FlashMoETopKRouter):
                    h = m.register_forward_hook(capture_route_hook)
                    is_registered = True
                    handles.append(h)
            assert is_registered, f"No FlashMoETopKRouter found in model"
            return handles
        
        def remove_hooks(handles):
            for h in handles:
                h.remove()
        
        if self.use_gptmodel and output_selected_experts:
            handles = register_moe_route_hooks(self.actor_module[0])
        else:
            handles = []

        with torch.no_grad():
            all_log_probs = []
            all_entropy = []
            all_router_logits = []
            all_selected_experts = []
            for batch_idx, mini_batch in enumerate(dataloader):
                output = self.forward_backward_batch(mini_batch, forward_only=True, post_process_fn=compute_logprobs_entropy_fn)
                if mpu.is_pipeline_last_stage(ignore_virtual=True):
                    # only on last rank. It should be on every tp rank
                    log_probs = output['log_probs'].to(torch.float32)
                    entropy = output['entropy'].to(torch.float32)
                else:
                    batch_size = mini_batch.batch['input_ids'].size(0)
                    response_length = mini_batch.batch['responses'].size(1)
                    log_probs = torch.empty(size=(batch_size, response_length),
                                            dtype=torch.float32,
                                            device=torch.cuda.current_device())
                    entropy = torch.empty(size=(batch_size, response_length),
                                          dtype=torch.float32,
                                          device=torch.cuda.current_device())

                # collect log_probs for each mini-batch
                all_log_probs.append(log_probs)
                all_entropy.append(entropy)
                if output_router_logits:
                    all_router_logits.append(output['router_logits'])
                    self.actor_module[0].module.module.router_logits_output.clear()
                if output_selected_experts:
                    all_selected_experts.append(output['selected_experts'])
                    self.actor_module[0].module.module.selected_experts_output.clear()

            # concat & broadcast all_log_probs across pp ranks
            all_log_probs = torch.concat(all_log_probs, dim=0) # [batch_size, seq_len]
            all_entropy = torch.concat(all_entropy, dim=0)
            torch.distributed.broadcast(tensor=all_log_probs,
                                        src=mpu.get_pipeline_model_parallel_last_rank(),
                                        group=mpu.get_pipeline_model_parallel_group(),
                                        async_op=False)
            torch.distributed.broadcast(tensor=all_entropy,
                                        src=mpu.get_pipeline_model_parallel_last_rank(),
                                        group=mpu.get_pipeline_model_parallel_group(),
                                        async_op=False)
            log_probs = all_log_probs
            entropy = all_entropy

            if len(all_router_logits) > 0:
                # concat mini batch router logits
                all_router_logits = torch.concat(all_router_logits, dim=0) # [batch_size, seq_len/sp, num_layers, num_experts]
            else:
                all_router_logits = None
            
            if len(all_selected_experts) > 0:
                # concat mini batch selected experts
                all_selected_experts = torch.concat(all_selected_experts, dim=0) # [batch_size, seq_len/sp, num_layers, topk_experts]
            else:
                all_selected_experts = None
        
        if self.use_gptmodel and output_selected_experts:
            remove_hooks(handles)

        if self.tf_config and self.tf_config.timers:
            timers = get_model_config(self.actor_module[0])
            name_to_min_max_time = self.tf_config.timers._get_global_min_max_time(
                names=self.timers_to_log,
                reset=True,
                barrier=False,
                normalizer=1.0,
            )
            metrics = {
                f'log_prob/{name}': name_to_min_max_time[name][1]
                for name in self.timers_to_log
            }
        else:
            metrics = {}

        self._clear_cached_tensors()
        # add empty cache after each compute
        torch.cuda.empty_cache()

        return log_probs, entropy, metrics, all_router_logits, all_selected_experts

    def make_minibatch_iterator(self, data: DataProto, ret_minibatch_size: bool = False) -> Iterable[DataProto]:
        """Make minibatch iterator for updating the actor

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64, where ``sequence_length = prompt_length + response_length``

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64

                ``responses``: tensor of shape [batch_size, response_length]. torch.int64. Note that responses = input_ids[:, -response_length:]

                ``old_log_probs``: tensor of shape [batch_size, response_length]. torch.float32. The log probability of responses.

                ``advantages``: tensor of shape [batch_size, response_length]. torch.float32. The advantages of responses.
                See PPO paper for details. https://arxiv.org/abs/1707.06347

        Returns:

        """
        select_keys = [
            'responses', 
            'input_ids', 
            'attention_mask', 
            'position_ids', 
            'old_log_probs', 
            'advantages', 
            'is_correct',
            'task',
        ]
        if 'rollout_log_probs' in data.batch.keys():
            select_keys.append('rollout_log_probs')
        if self.config.use_kl_loss:
            select_keys.append('ref_log_prob')
        if self.config.reuse_router_logits:
            select_keys.append('past_router_logits')
        if self.config.reuse_selected_experts:
            select_keys.append('past_selected_experts')
        if 'response_mask' in data.batch.keys():
            select_keys.append('response_mask')
        data = data.select(batch_keys=select_keys)
        # no shuffle for dynamic_bsz
        if data.meta_info.get('partial_rollout', False):
            mini_batch_size = calculate_optimal_mini_batch_size(
                total_batch_size=data.batch.batch_size[0],
                target_mini_batch_size=self.config.ppo_mini_batch_size,
                train_num_batches=data.meta_info['num_minibatchs'],
                auto_fix_minibatchsize=data.meta_info['auto_fix_minibatchsize'],
            )
        else:
            mini_batch_size=self.config.ppo_mini_batch_size
        data_iter = data.make_iterator(mini_batch_size=mini_batch_size, epochs=self.config.ppo_epochs)
        if ret_minibatch_size:
            return data_iter, mini_batch_size
        else:
            return data_iter

    def forward_backward_batch(self, data: DataProto, forward_only=False, post_process_fn=None,
                               reuse_router_logits=False, reuse_selected_experts=False):
        """
        We assume:
        - The model takes input: (input_ids, attention_mask, position_ids). No rmpad for the input
        - The communication shape is (total_nnz_pad_to_sp // tp_size, 1, hidden_size) if sequence parallel is enabled

        NOTE(gh): 1. `forward_backward_batch` is used for both infer and train
                  2. `data` is assumed as a mini-batch, the batch should be splitted into mini-batches outside
                  3. `data.meta_info` provide the data config like micro_batch_size, use_dynamic_bsz, ...
        """
        if self.use_gptmodel:
            if reuse_router_logits:
                raise NotImplementedError("reuse_router_logits hasn't been verified for GPTModel.")

        # broadcast from last pp rank to all other pp ranks
        # TODO: actually, we just need to control the sampling order.
        mini_batch = data.batch
        broadcast_dict_tensor(mini_batch,
                              src=mpu.get_pipeline_model_parallel_last_rank(),
                              group=mpu.get_pipeline_model_parallel_group())
        # split into micro-batches
        mini_batch['attention_mask'] = mini_batch['attention_mask'].to(bool)

        output_router_logits = data.meta_info.get('output_router_logits', False)
        output_selected_experts = data.meta_info.get('output_selected_experts', False)
        mini_batch_size = data.meta_info['mini_batch_size']
        micro_batch_size = data.meta_info['micro_batch_size']
        temperature = data.meta_info['temperature']
        use_dynamic_bsz = data.meta_info['use_dynamic_bsz']
        max_token_len = data.meta_info['max_token_len']
        adv_estimator = data.meta_info['adv_estimator']
        entropy_coeff = data.meta_info.get('entropy_coef', 0.0)
        use_gptmodel = self.use_gptmodel
        has_multi_modal_inputs = 'multi_modal_inputs' in data.non_tensor_batch.keys()

        # split into micro batches
        if use_dynamic_bsz:
            micro_batches, indices = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len,
                                                            dp_group=mpu.get_data_parallel_group(),
                                                            strict=data.meta_info.get('use_strict_seqlen_balancing', False))
            if has_multi_modal_inputs:
                # deal with multimodal input partition
                for batch_num, partition in enumerate(indices):
                    micro_batches[batch_num]['multi_modal_inputs'] = data.non_tensor_batch['multi_modal_inputs'][partition]
        else:
            micro_batches = mini_batch.split(micro_batch_size)
            if has_multi_modal_inputs:
                assert False, "currently not support directly split for omni model"

        n_micro_batch = len(micro_batches)
        if not forward_only:
            correct_mini_bsz = (
                (mini_batch["is_correct"] == 1)
                .sum()
                .detach()
                .item()
            )
            wrong_mini_bsz = (
                (mini_batch["is_correct"] == 0)
                .sum()
                .detach()
                .item()
            )

            non_tensor_batch = data.non_tensor_batch
            raw_unique_tasks = non_tensor_batch["raw_unique_tasks"][0]
            unique_tasks = non_tensor_batch["unique_tasks"][0]
            task_dict = {x: y for x, y in zip(unique_tasks, raw_unique_tasks)}  # task_dict is a dict of task_id to task_name

        def create_high_entropy_mask(entropy, response_mask, top_ratio=0.2):
            """
            为每个样本创建top entropy tokens mask
            Args:
                entropy: (batch_size, response_length) - 每个token的entropy
                response_mask: (batch_size, response_length) - 有效token的mask
                top_ratio: float - 保留的高熵token比例，默认0.2（即20%）
            Returns:
                top_entropy_mask: (batch_size, response_length) - top entropy tokens的mask
            """
            if top_ratio >= 1.0:
                return response_mask
            batch_size, response_length = entropy.shape
            high_entropy_mask = torch.zeros_like(entropy, dtype=torch.int64)
            for i in range(batch_size):
                sample_entropy = entropy[i]  # (response_length,)
                sample_response_mask = response_mask[i]  # (response_length,)
                valid_positions = sample_response_mask.nonzero(as_tuple=True)[0]
                if len(valid_positions) > 0:
                    valid_entropy = sample_entropy[valid_positions]
                    top_k = max(1, int(len(valid_entropy) * top_ratio))
                    _, top_indices = torch.topk(valid_entropy, k=top_k, largest=True)
                    top_positions = valid_positions[top_indices]
                    high_entropy_mask[i, top_positions] = True
            return high_entropy_mask & response_mask

        # TODO(stcy): compatible with gptmodel.
        def loss_func_gptmodel_for_all_pp(output_tensor=None, data=None):
            output_data = (None, None, {})
            if mpu.is_pipeline_last_stage():
                output_data = loss_func(output_tensor, data, rmpad_data=None)

            from megatron.core.transformer.moe.flashmoe_router import clear_load_balancing_loss, clear_router_z_loss
            clear_load_balancing_loss()
            clear_router_z_loss()
            return output_data

        def loss_func(output, data, rmpad_data=None):
            # When use_gptmodel=True, For memory efficiency
            # We move calculation of entropy to compute_log_probs, forward_only == True
            if forward_only:
                if post_process_fn is None:
                    return 1.0, {'logits': output.logits}
                else:
                    if use_gptmodel:
                        return 1.0, post_process_fn(output, data)
                    else:
                        return 1.0, post_process_fn(output, data, rmpad_data)

            input_ids = data['input_ids']
            responses = data['responses']
            batch_size, seqlen = input_ids.shape
            response_length = responses.size(1)
            attention_mask = data['attention_mask']
            old_log_probs = data['old_log_probs']
            rollout_log_probs = data.get('rollout_log_probs', None)
            advantages = data['advantages']
            tasks = data['task']
            if 'response_mask' in data:
                response_mask = data['response_mask']
            else:
                response_mask = attention_mask[:, -response_length:]

            is_correct_tensor = data["is_correct"]
            correct_mask = is_correct_tensor == 1
            wrong_mask = is_correct_tensor == 0
            correct_micro_bsz = correct_mask.sum().detach().item()
            wrong_micro_bsz = wrong_mask.sum().detach().item()

            if use_gptmodel:
                # get entropy & log_probs, only return response part: (bsz, seqlen) -> (bsz, response_length)
                log_probs = output["log_probs"][:, -response_length - 1 : -1].squeeze(-1).contiguous()
                entropy = output["entropy"][:, -response_length - 1 : -1].squeeze(-1).contiguous()
            else:
                # NOTE(gh): calculate entropy & log_probs in rmpad mode, to avoid cuda oom
                logits_rmpad = output['logits'] # (total_nnz, 1, vocab_size//tp)
                labels_rmpad = rmpad_data['labels'] # (total_nnz, 1)
                indices = rmpad_data['indices']
                cu_seqlens = rmpad_data['cu_seqlens']

                logits_rmpad.div_(temperature)

                # calculate entropy & log_probs
                if entropy_coeff == 0.0:
                    with torch.no_grad():
                        # NOTE(gh): workaround to avoid inplaced logits error when call backward
                        entropy_rmpad = vocab_parallel_entropy(logits_rmpad) # (total_nnz, 1)
                    log_probs_rmpad = vocab_parallel_log_probs_from_logits(logits_rmpad, labels_rmpad) # (total_nnz, 1)
                else:
                    logits_rmpad_back = logits_rmpad.clone()
                    log_probs_rmpad = vocab_parallel_log_probs_from_logits(logits_rmpad, labels_rmpad)  # (total_nnz, 1)
                    logits_rmpad = logits_rmpad_back
                    entropy_rmpad = vocab_parallel_entropy(logits_rmpad)  # (total_nnz, 1)

                # pad back: (total_nnz, 1) -> (bsz, seqlen)
                entropy = pad_input(hidden_states=entropy_rmpad, indices=indices, batch=batch_size, seqlen=seqlen)
                log_probs = pad_input(hidden_states=log_probs_rmpad, indices=indices, batch=batch_size, seqlen=seqlen)

                # only return response part: (bsz, seqlen) -> (bsz, response_length)
                entropy = entropy[:, -response_length - 1: -1].squeeze(-1).contiguous()  # (bsz, response_length)
                log_probs = log_probs[:, -response_length - 1: -1].squeeze(-1).contiguous()  # (bsz, response_length)

            high_entropy_mask = create_high_entropy_mask(entropy, response_mask, top_ratio=self.config.top_entropy_ratio)
            # calculate loss
            (
                (pg_loss, correct_pg_loss, wrong_pg_loss),
                (pg_clipfrac, correct_pg_clipfrac, wrong_pg_clipfrac),
                (pg_clipfrac2, correct_pg_clipfrac2, wrong_pg_clipfrac2),
                (ratio_behav_clipfrac, correct_ratio_behav_clipfrac, wrong_ratio_behav_clipfrac),
                (ppo_kl, correct_ppo_kl, wrong_ppo_kl),
                (ratio_metrics, correct_ratio_metrics, wrong_ratio_metrics, ratio_behav_metrics),
                (soft_weight_metrics, correct_soft_weight_metrics, wrong_soft_weight_metrics),
                (task_wise_pg_loss, task_wise_pg_clipfrac, task_wise_ppo_kl),
                (ratio_all_close_one, ratio_mean, ratio_max, ratio_min),
                (token_mult_prob_error, sampling_importance_ratio, approx_entropy),
                (logprob_diff_mean, logprob_diff_max, logprob_diff_min, logprob_diff_abs_mean)
            ) = core_algos.compute_policy_loss(
                old_log_prob=old_log_probs,
                rollout_log_prob=rollout_log_probs,
                log_prob=log_probs,
                advantages=advantages,
                eos_mask=high_entropy_mask if self.config.enable_20_80_rule else response_mask, # 20/80
                neg_cliprange=self.config.neg_clip_ratio,
                pos_cliprange=self.config.pos_clip_ratio,
                neg_cliprange2=self.config.neg_clip_ratio2,
                use_soft_loss=self.config.use_soft_loss,
                soft_temperature_neg=self.config.soft_temperature_neg,
                soft_temperature_pos=self.config.soft_temperature_pos,
                use_unbiased_loss=self.config.use_unbiased_loss,
                use_sequence_loss=self.config.use_sequence_loss,
                use_importance_sampling_correction=self.config.use_importance_sampling_correction,
                ratio_behav_clamp_max=self.config.ratio_behav_clamp_max,
                ratio_behav_clamp_min=self.config.ratio_behav_clamp_min,
                stop_gradient_for_is_correction=self.config.stop_gradient_for_is_correction,
                use_sample_avg_loss=self.config.use_sample_avg_loss,
                input_correct_mask=correct_mask,
                input_wrong_mask=wrong_mask,
                tasks=tasks,
                task_dict=task_dict,
                use_true_token_loss=self.config.use_true_token_loss
            )

            # compute entropy loss from entropy
            high_entropy_loss, correct_high_entropy_loss, wrong_high_entropy_loss = (
                core_algos.calculate_mask_average_with_correct_and_wrong(
                    metric=entropy,
                    input_correct_mask=correct_mask,
                    input_wrong_mask=wrong_mask,
                    mask=high_entropy_mask,
                    use_sample_avg_loss=self.config.use_sample_avg_loss,
                    use_unbiased_loss=self.config.use_unbiased_loss,
                )
            )

            entropy_loss, correct_entropy_loss, wrong_entropy_loss = (
                core_algos.calculate_mask_average_with_correct_and_wrong(
                    metric=entropy,
                    input_correct_mask=correct_mask,
                    input_wrong_mask=wrong_mask,
                    mask=response_mask,
                    use_sample_avg_loss=self.config.use_sample_avg_loss,
                    use_unbiased_loss=self.config.use_unbiased_loss,
                )
            )

            task_wise_entropy_loss = core_algos.calculate_mask_average_by_task(
                metric=entropy,
                mask=response_mask,
                tasks=tasks,
                task_dict=task_dict,
            )

            correct_entropy = entropy[correct_mask]
            wrong_entropy = entropy[wrong_mask]
            entropy_metrics = core_algos.get_detailed_metrics(
                    entropy,
                    mask=response_mask,
                    metric_name="entropy",
                    prefix="all",
                )
            correct_entropy_metrics = core_algos.get_detailed_metrics(
                    correct_entropy,
                    mask=response_mask[correct_mask],
                    metric_name="entropy",
                    prefix="correct",
                )
            wrong_entropy_metrics = core_algos.get_detailed_metrics(
                    wrong_entropy,
                    mask=response_mask[wrong_mask],
                    metric_name="entropy",
                    prefix="wrong",
                )

            def _prepare_for_metrics_avg(_cur_metric, _micro_bsz, _mini_bsz):
                if self.config.use_sample_avg_loss and self.config.use_dynamic_bsz:
                    if _mini_bsz > 0:
                        return _cur_metric.detach().item() * (
                            n_micro_batch * _micro_bsz / _mini_bsz
                        )
                    else:
                        return 0.0
                return _cur_metric.detach().item()

            def _get_metric_value(_cur_metric):
                return _cur_metric.detach().item()

            policy_loss = pg_loss - high_entropy_loss * entropy_coeff

            if self.config.use_kl_loss:
                ref_log_prob = data['ref_log_prob']
                # compute kl loss
                kld = core_algos.kl_penalty(logprob=log_probs,
                                            ref_logprob=ref_log_prob,
                                            kl_penalty=self.config.kl_loss_type)

                kl_loss, correct_kl_loss, wrong_kl_loss = (
                    core_algos.calculate_mask_average_with_correct_and_wrong(
                        metric=kld,
                        input_correct_mask=correct_mask,
                        input_wrong_mask=wrong_mask,
                        mask=response_mask,
                        use_sample_avg_loss=self.config.use_sample_avg_loss,
                        use_unbiased_loss=self.config.use_unbiased_loss,
                    )
                )
                if self.config.kl_loss_coef != 0:
                    policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef

            if self.config.report_router_kl_loss:
                past_router_logits = data['past_router_logits']
                del data['past_router_logits']
                router_logits_output = self.actor_module[0].module.module.router_logits_output

                pp_rank = mpu.get_pipeline_model_parallel_rank()
                pp_size = mpu.get_pipeline_model_parallel_world_size()

                # router_logits (total_nnz, n_layer, n_experts)
                router_logits = router_logits_output.router_logits
                if len(router_logits) > 1:
                    router_logits = torch.cat(router_logits, dim=0)
                else:
                    router_logits = router_logits[0]
                self.actor_module[0].module.module.router_logits_output.clear() # 这里只删了最后一个pp的router_logits，可能有问题

                with torch.no_grad():
                    router_kl_loss = self.kl_loss(nn.functional.log_softmax(router_logits.to('cuda'), dim=-1, dtype=torch.float32),
                                                nn.functional.log_softmax(past_router_logits.to('cuda'), dim=-1, dtype=torch.float32)
                                                ).sum(dim=-1, keepdim=False)

                attn_mask_router = attention_mask.unsqueeze(-1).expand_as(router_kl_loss)
                router_kl_loss, correct_kl_loss, wrong_kl_loss = (
                    core_algos.calculate_mask_average_with_correct_and_wrong(
                        metric=router_kl_loss,
                        input_correct_mask=correct_mask,
                        input_wrong_mask=wrong_mask,
                        mask=attn_mask_router,
                        use_sample_avg_loss=self.config.use_sample_avg_loss,
                        use_unbiased_loss=self.config.use_unbiased_loss,
                    )
                )

            if not self.config.use_true_token_loss:
                # NOTE(gh): scale policy loss for dynamic bsz
                policy_loss = policy_loss * n_micro_batch / (mini_batch_size / len(data))

            metrics = {}
            # will be averaged across micro batches
            report_data = {
                "actor/entropy_loss": _prepare_for_metrics_avg(
                    entropy_loss,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                ),
                f"top{self.config.top_entropy_ratio}_entropy/entropy_loss": _prepare_for_metrics_avg(
                    high_entropy_loss,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                ),
                "actor/pg_loss": _prepare_for_metrics_avg(
                    pg_loss,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                ),
                "actor/pg_clipfrac": _prepare_for_metrics_avg(
                    pg_clipfrac,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                ),
                "actor/pg_clipfrac2": _prepare_for_metrics_avg(
                    pg_clipfrac2,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                ),
                "actor/ratio_behav_clipfrac": _prepare_for_metrics_avg(
                    ratio_behav_clipfrac,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                ),
                "actor/ppo_kl": _prepare_for_metrics_avg(
                    ppo_kl,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                ),
                "actor/ratio_mean": _prepare_for_metrics_avg(
                    ratio_mean,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                ),
                "actor/ratio_max": _prepare_for_metrics_avg(
                    ratio_max,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                ),
                "actor/ratio_min": _prepare_for_metrics_avg(
                    ratio_min,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                ),
                "actor/ratio_max_real": _get_metric_value(ratio_max),
                "actor/ratio_min_real": _get_metric_value(ratio_min),
                "actor/correct_entropy_loss": _prepare_for_metrics_avg(
                    correct_entropy_loss,
                    _micro_bsz=correct_micro_bsz,
                    _mini_bsz=correct_mini_bsz,
                ),
                f"top{self.config.top_entropy_ratio}_entropy/correct_entropy_loss": _prepare_for_metrics_avg(
                    correct_high_entropy_loss,
                    _micro_bsz=correct_micro_bsz,
                    _mini_bsz=correct_mini_bsz,
                ),
                "actor/correct_pg_loss": _prepare_for_metrics_avg(
                    correct_pg_loss,
                    _micro_bsz=correct_micro_bsz,
                    _mini_bsz=correct_mini_bsz,
                ),
                "actor/correct_pg_clipfrac": _prepare_for_metrics_avg(
                    correct_pg_clipfrac,
                    _micro_bsz=correct_micro_bsz,
                    _mini_bsz=correct_mini_bsz,
                ),
                "actor/correct_pg_clipfrac2": _prepare_for_metrics_avg(
                    correct_pg_clipfrac2,
                    _micro_bsz=correct_micro_bsz,
                    _mini_bsz=correct_mini_bsz,
                ),
                "actor/correct_ratio_behav_clipfrac": _prepare_for_metrics_avg(
                    correct_ratio_behav_clipfrac,
                    _micro_bsz=correct_micro_bsz,
                    _mini_bsz=correct_mini_bsz,
                ),
                "actor/correct_ppo_kl": _prepare_for_metrics_avg(
                    correct_ppo_kl,
                    _micro_bsz=correct_micro_bsz,
                    _mini_bsz=correct_mini_bsz,
                ),
                "actor/wrong_entropy_loss": _prepare_for_metrics_avg(
                    wrong_entropy_loss,
                    _micro_bsz=wrong_micro_bsz,
                    _mini_bsz=wrong_mini_bsz,
                ),
                f"top{self.config.top_entropy_ratio}_entropy/wrong_entropy_loss": _prepare_for_metrics_avg(
                    wrong_high_entropy_loss,
                    _micro_bsz=wrong_micro_bsz,
                    _mini_bsz=wrong_mini_bsz,
                ),
                "actor/wrong_pg_loss": _prepare_for_metrics_avg(
                    wrong_pg_loss,
                    _micro_bsz=wrong_micro_bsz,
                    _mini_bsz=wrong_mini_bsz,
                ),
                "actor/wrong_pg_clipfrac": _prepare_for_metrics_avg(
                    wrong_pg_clipfrac,
                    _micro_bsz=wrong_micro_bsz,
                    _mini_bsz=wrong_mini_bsz,
                ),
                "actor/wrong_pg_clipfrac2": _prepare_for_metrics_avg(
                    wrong_pg_clipfrac2,
                    _micro_bsz=wrong_micro_bsz,
                    _mini_bsz=wrong_mini_bsz,
                ),
                "actor/wrong_ratio_behav_clipfrac": _prepare_for_metrics_avg(
                    wrong_ratio_behav_clipfrac,
                    _micro_bsz=wrong_micro_bsz,
                    _mini_bsz=wrong_mini_bsz,
                ),
                "actor/wrong_ppo_kl": _prepare_for_metrics_avg(
                    wrong_ppo_kl,
                    _micro_bsz=wrong_micro_bsz,
                    _mini_bsz=wrong_mini_bsz,
                ),
                "actor/lr": self.actor_optimizer.param_groups[0]['lr'],
                "actor/ratio_all_close_one": ratio_all_close_one
            }

            if rollout_log_probs is not None:
                report_data["actor/token_mult_prob_error"] = _prepare_for_metrics_avg(
                    token_mult_prob_error,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )
                report_data["actor/sampling_importance_ratio"] = _prepare_for_metrics_avg(
                    sampling_importance_ratio,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )
                report_data["actor/approx_entropy"] = _prepare_for_metrics_avg(
                    approx_entropy,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )
                report_data["actor/logprob_diff_mean"] = _prepare_for_metrics_avg(
                    logprob_diff_mean,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )
                report_data["actor/logprob_diff_max"] = _prepare_for_metrics_avg(
                    logprob_diff_max,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )
                report_data["actor/logprob_diff_min"] = _prepare_for_metrics_avg(
                    logprob_diff_min,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )
                report_data["actor/logprob_diff_max_real"] = _get_metric_value(logprob_diff_max)
                report_data["actor/logprob_diff_min_real"] = _get_metric_value(logprob_diff_min)
                report_data["actor/logprob_diff_abs_mean"] = _prepare_for_metrics_avg(
                    logprob_diff_abs_mean,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )

            if soft_weight_metrics is not None:
                for key, val in soft_weight_metrics.items():
                    report_data[f"actor/soft_weight_metrics/{key}"] = _prepare_for_metrics_avg(
                        val,
                        _micro_bsz=len(data),
                        _mini_bsz=self.config.ppo_mini_batch_size,
                    )
            
            if correct_soft_weight_metrics is not None:
                for key, val in correct_soft_weight_metrics.items():
                    report_data[f"actor/correct_soft_weight_metrics/{key}"] = _prepare_for_metrics_avg(
                        val,
                        _micro_bsz=len(data),
                        _mini_bsz=self.config.ppo_mini_batch_size,
                    )

            if wrong_soft_weight_metrics is not None:
                for key, val in wrong_soft_weight_metrics.items():
                    report_data[f"actor/wrong_soft_weight_metrics/{key}"] = _prepare_for_metrics_avg(
                        val,
                        _micro_bsz=len(data),
                        _mini_bsz=self.config.ppo_mini_batch_size,
                    )

            for key, val in ratio_metrics.items():
                report_data[f"actor/ratio_metrics/{key}"] = _prepare_for_metrics_avg(
                    val,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )

            for key, val in ratio_behav_metrics.items():
                report_data[f"actor/ratio_behav_metrics/{key}"] = _prepare_for_metrics_avg(
                    val,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )
                if "min" in key or "max" in key:
                    report_data[f"actor/ratio_behav_metrics/{key}_real"] = _get_metric_value(val)

            for key, val in correct_ratio_metrics.items():
                report_data[f"actor/correct_ratio_metrics/{key}"] = _prepare_for_metrics_avg(
                    val,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )

            for key, val in wrong_ratio_metrics.items():
                report_data[f"actor/wrong_ratio_metrics/{key}"] = _prepare_for_metrics_avg(
                    val,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )

            for key, val in entropy_metrics.items():
                report_data[f"actor/entropy_metrics/{key}"] = _prepare_for_metrics_avg(
                    val,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )

            for key, val in correct_entropy_metrics.items():
                report_data[f"actor/correct_entropy_metrics/{key}"] = _prepare_for_metrics_avg(
                    val,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )

            for key, val in wrong_entropy_metrics.items():
                report_data[f"actor/wrong_entropy_metrics/{key}"] = _prepare_for_metrics_avg(
                    val,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )

            for task, task_entropy_loss in task_wise_entropy_loss.items():
                report_data[f"actor/task_wise_entropy_loss/{task}"] = _prepare_for_metrics_avg(
                    task_entropy_loss,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )
            for task, task_pg_loss in task_wise_pg_loss.items():
                report_data[f"actor/task_wise_pg_loss/{task}"] = _prepare_for_metrics_avg(
                    task_pg_loss,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )
            for task, task_ppo_kl in task_wise_ppo_kl.items():
                report_data[f"actor/task_wise_ppo_kl/{task}"] = _prepare_for_metrics_avg(
                    task_ppo_kl,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )
            for task, task_pg_clipfrac in task_wise_pg_clipfrac.items():
                report_data[f"actor/task_wise_pg_clipfrac/{task}"] = _prepare_for_metrics_avg(
                    task_pg_clipfrac,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )


            if self.config.use_kl_loss:
                report_data["actor/kl_loss"] = _prepare_for_metrics_avg(
                    kl_loss,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )
                report_data["actor/correct_kl_loss"] = _prepare_for_metrics_avg(
                    correct_kl_loss,
                    _micro_bsz=correct_micro_bsz,
                    _mini_bsz=correct_mini_bsz,
                )
                report_data["actor/wrong_kl_loss"] = _prepare_for_metrics_avg(
                    wrong_kl_loss,
                    _micro_bsz=wrong_micro_bsz,
                    _mini_bsz=wrong_mini_bsz,
                )
                report_data['actor/kl_coef'] = self.config.kl_loss_coef
            
            if self.config.report_router_kl_loss:
                report_data["actor/router_kl_loss"] = _prepare_for_metrics_avg(
                    router_kl_loss,
                    _micro_bsz=len(data),
                    _mini_bsz=self.config.ppo_mini_batch_size,
                )

            # reduce loss across dp
            if self.config.use_dp_reduce_loss:
                dp_group=mpu.get_data_parallel_group()
                report_data['actor/entropy_loss_dp_reduce'] = \
                    dp_reduce_mean_for_val(report_data['actor/entropy_loss'], dp_group)
                report_data['actor/pg_loss_dp_reduce'] = \
                    dp_reduce_mean_for_val(report_data['actor/pg_loss'], dp_group)
                report_data['actor/kl_loss_dp_reduce'] = \
                    dp_reduce_mean_for_val(report_data['actor/kl_loss'], dp_group)

            append_to_dict(metrics, report_data)

            if self.config.use_true_token_loss:
                token_num = response_mask.sum()
                return policy_loss / mpu.get_context_parallel_world_size(), token_num, metrics
            
            return policy_loss, metrics

        def rmpad_batch(batch):
            input_ids = batch['input_ids']
            attention_mask = batch['attention_mask']
            position_ids = batch['position_ids']
            past_router_logits = batch.get('past_router_logits', None)
            past_selected_experts = batch.get('past_selected_experts', None)

            batch_size, sequence_length = input_ids.shape
            # rmpad: (bsz, seqlen) -> (total_nnz, 1)
            input_ids_rmpad, indices, cu_seqlens, max_seqlen_in_batch, *_ = \
                unpad_input(input_ids.unsqueeze(dim=-1), attention_mask)  # (total_nnz, 1)
            input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=0)

            if reuse_router_logits and past_router_logits is not None:
                with torch.no_grad():
                    past_router_logits = past_router_logits.to('cuda')
                    sp_size = mpu.get_tensor_model_parallel_world_size()
                    if sp_size > 1:
                        past_router_logits = past_router_logits.transpose(0, 1) # (seqlen/sp, bsz, num_layers, num_experts)
                        past_router_logits = tensor_parallel.gather_from_sequence_parallel_region(past_router_logits, tensor_parallel_output_grad=False)
                        past_router_logits = past_router_logits.transpose(0, 1) # (bsz, seqlen, num_layers, num_experts)
                    past_router_logits_rmpad = index_first_axis(rearrange(past_router_logits.unsqueeze(2), "b s ... -> (b s) ..."),
                                                                indices).transpose(0, 1) # (1, total_nnz, num_layers, num_routers)
            else:
                past_router_logits_rmpad = None
            
            if reuse_selected_experts and past_selected_experts is not None:
                with torch.no_grad():
                    past_selected_experts = past_selected_experts.to('cuda')
                    sp_size = mpu.get_tensor_model_parallel_world_size()
                    if sp_size > 1:
                        past_selected_experts = past_selected_experts.transpose(0, 1) # (seqlen/sp, bsz, num_layers, topk_experts)
                        past_selected_experts = tensor_parallel.gather_from_sequence_parallel_region(past_selected_experts, tensor_parallel_output_grad=False)
                        past_selected_experts = past_selected_experts.transpose(0, 1) # (bsz, seqlen, num_layers, topk_experts)
                    past_selected_experts_rmpad = index_first_axis(rearrange(past_selected_experts.unsqueeze(2), "b s ... -> (b s) ..."),
                                                                indices).transpose(0, 1) # (1, total_nnz, num_layers, topk_experts)
            else:
                past_selected_experts_rmpad = None

            # return rmpad data
            rmpad_data = {
                'input_ids': input_ids_rmpad,
                'labels': input_ids_rmpad_rolled,
                'indices': indices,
                'cu_seqlens': cu_seqlens,
                'max_seqlen_in_batch': max_seqlen_in_batch,
                'past_router_logits': past_router_logits_rmpad,
                'past_selected_experts': past_selected_experts_rmpad,
                'batch_size': batch_size,
                'sequence_length': sequence_length,
            }
            return rmpad_data

        def forward_step_gptmodel(batch_iter, model):
            batch = next(batch_iter)
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            position_ids = batch["position_ids"]
            past_selected_experts = batch.get('past_selected_experts', None)

            if forward_only:
                @torch.no_grad()
                def logits_processor(logits, label):
                    logits.div_(temperature)

                    if adv_estimator == AdvantageEstimator.GRPO_OVERTHINKING:
                        entropy = vocab_parallel_entropy(logits)
                        log_probs = vocab_parallel_log_probs_from_logits(logits, label) # (total_nnz, 1)
                    else:
                        log_probs = vocab_parallel_log_probs_from_logits(logits, label) # (total_nnz, 1)
                        entropy = torch.zeros_like(log_probs)

                    return {
                        'log_probs': log_probs,
                        'entropy': entropy
                    }
            else:
                def logits_processor(logits, label):
                    logits.div_(temperature)

                    # calculate entropy & log_probs
                    if entropy_coeff == 0.0:
                        with torch.no_grad():
                            # NOTE(gh): workaround to avoid inplaced logits error when call backward
                            entropy = vocab_parallel_entropy(logits) # (total_nnz, 1)
                        log_probs = vocab_parallel_log_probs_from_logits(logits, label)
                    else:
                        # clone is vital because vocab_parallel_log_probs_from_logits will modify logits
                        logits_backup = logits.clone()
                        log_probs = vocab_parallel_log_probs_from_logits(logits, label)  # (total_nnz, 1)
                        logits = logits_backup
                        entropy = vocab_parallel_entropy(logits)  # (total_nnz, 1)

                    return {
                        "log_probs": log_probs,
                        "entropy": entropy,
                    }

            from verl.models.mcore import get_mcore_forward_fn

            forward_fn = get_mcore_forward_fn(self.hf_config)

            # support multimodal model
            kwargs = {}
            if self.is_omni_model or self.is_visual_model:
                seq_len = input_ids.size(1)
                if 'response_mask' in batch:
                    response_mask = batch['response_mask']
                    if seq_len - response_mask.size(1) == 1: # in multiturn, first token is prompt
                        response_mask = nn.functional.pad(response_mask, (1, 0), value=0)
                    response_mask = response_mask.bool()
                else:
                    response_length = batch['responses'].size(1)
                    prompt_length = seq_len - response_length
                    response_mask = attention_mask.clone()
                    response_mask[:, :prompt_length] = False

                assert response_mask.dtype == torch.bool
                prompt_mask = attention_mask & (~response_mask)
                multi_modal_kwargs = {
                    "multi_modal_inputs": batch['multi_modal_inputs'],
                    "audio_modality_token_id": self.audio_modality_token_id, 
                    "image_modality_token_id": self.image_modality_token_id,
                    "prompt_mask": prompt_mask,
                }
                kwargs.update(multi_modal_kwargs)

            output = forward_fn(
                model,
                input_ids,
                attention_mask,
                position_ids,
                sequence_parallel=self.tf_config.sequence_parallel,
                logits_processor=logits_processor,
                past_selected_experts=past_selected_experts,
                output_selected_experts=output_selected_experts,
                **kwargs,
            )
            return output, partial(loss_func_gptmodel_for_all_pp, data=batch)

        def forward_step_verl_model(batch_iter, model):
            # NOTE(gh): rmpad before model input, to reduce memory usage caused by padded output
            batch = next(batch_iter)
            rmpad_data = rmpad_batch(batch)
            output = model(**rmpad_data, output_router_logits=output_router_logits,
                           output_selected_experts=output_selected_experts) # (total_nnz, 1, vocab_size // tp)
            return output, partial(loss_func, data=batch, rmpad_data=rmpad_data)
        # batch should be a list of batches inside micro-batches
        batch_generator = make_batch_generator(micro_batches, vpp_size=len(self.actor_module))

        # for flash-attn: (seq_len, batch_size, hidden_size) = (mbs*seq_len, 1, hidden_size)
        # TODO(stcy): check if there is difference between two forward_backward_func?
        if self.use_gptmodel:
            if not self.enable_get_args:
                from verl.utils.qwen3_megatron_utils import get_forward_backward_func
            else:
                from megatron.core.pipeline_parallel import get_forward_backward_func
            forward_backward_func = get_forward_backward_func()
            forward_step = forward_step_gptmodel
        else:
            from megatron.core.pipeline_parallel import get_forward_backward_func
            forward_backward_func = get_forward_backward_func()
            forward_step = forward_step_verl_model

        losses_reduced = forward_backward_func(
            forward_step_func=forward_step,
            data_iterator=batch_generator,
            model=self.actor_module,
            num_microbatches=n_micro_batch,
            seq_length=max_token_len,
            micro_batch_size=1,
            forward_only=forward_only,
        )

        # loss_reduces contains the stats returned from loss_func
        if forward_only and mpu.is_pipeline_last_stage(ignore_virtual=True):
            losses_reduced_gather = {key: [] for key in losses_reduced[0].keys()}
            for metrics_per_micro_batch in losses_reduced:
                for key, val in metrics_per_micro_batch.items():
                    losses_reduced_gather[key].append(val)
            losses_reduced = {key: torch.cat(val, dim=0) for key, val in losses_reduced_gather.items()}
            # log_probs need to revert indices
            if use_dynamic_bsz: 
                indices_copy = list(itertools.chain.from_iterable(indices))
                revert_indices = torch.tensor(get_reverse_idx(indices_copy), dtype=torch.long)
                losses_reduced = {key: val[revert_indices] for key, val in losses_reduced.items()}

        if output_router_logits and forward_only:
            router_logits_output = self.actor_module[0].module.module.router_logits_output
            router_logits = router_logits_output.router_logits # num_micros * (micro_bsz, seqlen, n_layer, n_experts)

            # this will calculate on CPU, maybe slow
            if len(router_logits) > 1:
                router_logits = torch.cat(router_logits, dim=0)
            else:
                router_logits = router_logits[0]

            if use_dynamic_bsz:
                indices_copy = list(itertools.chain.from_iterable(indices))
                revert_indices = torch.tensor(get_reverse_idx(indices_copy), dtype=torch.long)
                router_logits = router_logits[revert_indices]

            if mpu.is_pipeline_last_stage(ignore_virtual=True):
                losses_reduced['router_logits'] = router_logits
            else:
                losses_reduced = {'router_logits': router_logits}
        
        if output_selected_experts and forward_only:
            selected_experts_output = self.actor_module[0].module.module.selected_experts_output
            selected_experts = selected_experts_output.selected_experts # num_micros * (micro_bsz, seqlen, n_layer, topk_experts)
            
            # this will calculate on CPU, maybe slow
            if len(selected_experts) > 1:
                selected_experts = torch.cat(selected_experts, dim=0)
            else:
                selected_experts = selected_experts[0]
                
            if use_dynamic_bsz:
                indices_copy = list(itertools.chain.from_iterable(indices))
                revert_indices = torch.tensor(get_reverse_idx(indices_copy), dtype=torch.long)
                selected_experts = selected_experts[revert_indices]
                
            if mpu.is_pipeline_last_stage(ignore_virtual=True):
                losses_reduced['selected_experts'] = selected_experts
            else:
                losses_reduced = {'selected_experts': selected_experts}

        if not forward_only and use_dynamic_bsz:
            # append metrics about dynamic-batch-size
            losses_reduced.append(
                log_seqlen_unbalance(mini_batch['attention_mask'].sum(dim=1).tolist(), indices, 'actor_microbatch_seqlen'))

        return losses_reduced

    def update_policy(self, dataloader: Iterable[DataProto]) -> Dict:
        """Update the policy with an iterator of DataProto

        Args:
            dataloader (Iterable[DataProto]): an iterator over the DataProto that returns by ``make_minibatch_iterator``
                The keys of each data batch is described in the make_minibatch_iterator.

        Returns:
            Dict: a dictionary containing the statistics. Note that the statistics are only valid in the last pp stage
            and users have to combine the output in each dp rank manually.

        """
        for model in self.actor_module:
            model.train()

        metrics = {}
        for idx, mini_batch in enumerate(dataloader):
            # trigger gc manually to make all dp rank synchronize, avoiding lagger
            if self.manual_gc:
                collected = gc.collect()
                if torch.distributed.get_rank() == 0:
                    logger.info(f"TONGYI: mini batch {idx} Collected objects: {collected}")
            # data = data.batch.to(self.actor_module.device)
            self.actor_optimizer.zero_grad()
            # use use_contiguous_buffers_in_local_ddp and no overlap_dp_param_comm
            for chunk in self.actor_module:
                # if use distributed optimizer, zero grad buffer will be handled by optimizer
                chunk.zero_grad_buffer()

            # 这里显式传reuse_router_logits和reuse_selected_experts是体现算法逻辑
            # reuse_router_logits：只有第一个on-policy step用实时计算的router_logits，这样可以优化router；其余step都复用router_logits，此时router不被优化
            # reuse_selected_experts：所有step都复用selected_experts，此时每一步的router仍能被优化
            reuse_router_logits = idx > 0
            reuse_selected_experts = True

            if self.use_gptmodel:
                logger.warning(f"`reuse_router_logits` is set to False because GPTModel can't support it currently.")
                reuse_router_logits = False
    
            metric_mini_batch = self.forward_backward_batch(
                mini_batch,
                reuse_router_logits=reuse_router_logits,
                reuse_selected_experts=reuse_selected_experts,
            )

            if mini_batch.meta_info.get('output_router_logits', False):
                self.actor_module[0].module.module.router_logits_output.clear() # clear router logit buffer
            
            if mini_batch.meta_info.get('output_selected_experts', False):
                self.actor_module[0].module.module.selected_experts_output.clear() # clear selected experts buffer

            for metric in metric_mini_batch:
                append_to_dict(metrics, metric)  # append the metric from this mini-batch to global metrics.

            update_successful, grad_norm, num_zeros_in_grad = self.actor_optimizer.step()
            if update_successful:
                # allgather already execute in optimizer.step in new megatron
                pass
            else:
                raise NotImplementedError

            grad_metric = {
                'actor/grad_norm': grad_norm,
            }
            append_to_dict(metrics, grad_metric)

            raw_unique_tasks = mini_batch.non_tensor_batch["raw_unique_tasks"][0]
            check_task_metrics(metrics, raw_unique_tasks)

            if idx == 0 and mpu.is_pipeline_last_stage(ignore_virtual=True):
                metrics['actor/first_minibatch_pg_clipfrac'] = metrics['actor/pg_clipfrac'][:]
                metrics['actor/first_minibatch_ratio_all_close_one'] = metrics['actor/ratio_all_close_one'][:]
        
            tmp_metrics = {}
            for metric in metric_mini_batch:
                append_to_dict(tmp_metrics, metric)
            if mpu.is_pipeline_last_stage(ignore_virtual=True):
                metrics[f'actor/minibs_wise/pg_clipfrac/{idx}'] = tmp_metrics['actor/pg_clipfrac'][:]
                metrics[f'actor/minibs_wise/entropy_loss/{idx}'] = tmp_metrics['actor/entropy_loss'][:]
                metrics[f'actor/minibs_wise/ppo_kl/{idx}'] = tmp_metrics['actor/ppo_kl'][:]
                metrics[f'actor/minibs_wise/grad_norm/{idx}'] = [grad_norm][:]
                metrics[f'actor/minibs_wise/ratio_mean/{idx}'] = tmp_metrics['actor/ratio_mean'][:]
                metrics[f'actor/minibs_wise/ratio_max/{idx}'] = tmp_metrics['actor/ratio_max'][:]
                metrics[f'actor/minibs_wise/ratio_min/{idx}'] = tmp_metrics['actor/ratio_min'][:]
                metrics[f'minibs_wise/accuracy/{idx}'] = mini_batch.batch['is_correct'].tolist()

        self.actor_opt_param_scheduler.step(increment=1)

        if self.tf_config and self.tf_config.timers:
            name_to_min_max_time = self.tf_config.timers._get_global_min_max_time(
                names=self.timers_to_log,
                reset=True,
                barrier=False,
                normalizer=1.0,
            )
            metrics.update({
                f'timing_s/update_policy/{name}': name_to_min_max_time[name][1]
                for name in self.timers_to_log
            })

        self._clear_cached_tensors()
        # add empty cache after each compute
        torch.cuda.empty_cache()
        if mpu.is_pipeline_last_stage(ignore_virtual=True):
            metrics.pop('actor/ratio_all_close_one') # only first minibatch is meaningful

        return metrics

    def _clear_cached_tensors(self):
        """
        Clear cached input tensors in the actor module to free up gpu memory.
        """
        from megatron.core.utils import get_attr_wrapped_model
        for model in self.actor_module:
            set_input_tensor = get_attr_wrapped_model(model, "set_input_tensor")
            set_input_tensor([None])
