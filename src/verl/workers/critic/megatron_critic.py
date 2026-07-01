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
Implement a multiprocess PPOCritic
"""

import importlib
import itertools
from functools import partial
from packaging.version import Version
from typing import Iterable

import torch
import torch.distributed
from omegaconf import OmegaConf
from torch import nn
from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input, rearrange

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.workers.critic import BasePPOCritic
from verl.utils.megatron.pipeline_parallel import (compute_transformers_input_shapes, make_batch_generator)
from verl.utils.py_functional import append_to_dict
from verl.utils.torch_dtypes import PrecisionType
from verl.utils.torch_functional import masked_mean, broadcast_dict_tensor, split_dict_tensor_into_batches
from verl.utils.seqlen_balancing import rearrange_micro_batches, get_reverse_idx
from verl.utils.megatron import sequence_parallel as sp_utils
from verl.utils.megatron_utils import get_model_config
from megatron.core.optimizer import OptimizerConfig

from megatron.core import parallel_state as mpu
from megatron.core.distributed import finalize_model_grads
try:
    from verl.utils.qwen3_megatron_utils import get_forward_backward_func
except:
    from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.optimizer import DistributedOptimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler


class MegatronPPOCritic(BasePPOCritic):

    def __init__(self, config, model_config, hf_config, tf_config, critic_module: nn.ModuleList,
                 critic_optimizer: DistributedOptimizer, critic_optimizer_config: OptimizerConfig,
                 critic_opt_param_scheduler: OptimizerParamScheduler):
        super().__init__(config=config)
        self._validate_config(config)
        self.model_config = model_config
        self.hf_config = hf_config  # huggingface config
        self.tf_config = tf_config  # mcore transformer config

        self.critic_module = critic_module
        self.critic_optimizer = critic_optimizer
        self.critic_optimizer_config = critic_optimizer_config
        self.critic_opt_param_scheduler: OptimizerParamScheduler = critic_opt_param_scheduler

        # we create a separate nametuple for optimizer step so that global args won't affect it.
        self.optimizer_step_args = OmegaConf.create({
            'skip_grad': None,
            'overlap_dp_param_comm': False,
            'overlap_dp_grad_comm': False,
            'gradient_accumulation_steps': 1,
            'sequence_parallel': self.tf_config.sequence_parallel,
            'DDP_impl': 'local',
            'layernorm_allreduce_bucket_threshold': 0,
            'pipeline_model_parallel_split_rank': None,
            'reduce_grads_use_alltoall': False
        })

        # set finalize_model_grads for critic model
        config = get_model_config(self.critic_module[0])
        config.finalize_model_grads_func = finalize_model_grads

    def _validate_config(self, config) -> None:
        """Validate config options not implemented for Megatron backend"""
        assert config.get('ulysses_sequence_parallel_size', 1) == 1
        if config.shuffle:
            assert config.data_loader_seed is not None, f'If shuffle dataloader, seed must be manually set'
        if config.megatron.tensor_model_parallel_size == 1:
            print(f'[Warining] Because critic tp size == 1, set sp to False')
            config.megatron.sequence_parallel = False
        self.config = config

    def compute_values(self, data: DataProto) -> DataProto:
        for model in self.critic_module:
            model.eval()

        # data.batch = data.batch.to(self.critic_module.module.device)
        responses = data.batch['responses']
        attention_mask = data.batch['attention_mask']
        response_length = responses.size(1)

        def compute_logprobs_fn(output, data, rmpad_data=None):
            response = data["responses"]
            response_length = response.size(1)
            value = output['logits'].squeeze(-1).contiguous()
            return {"vpreds": value}

        mini_batch_size = data.meta_info['mini_batch_size']
        dataloader = data.make_iterator(mini_batch_size=mini_batch_size, epochs=1) # no shuffle
        with torch.no_grad():
            all_values = []
            for batch_idx, mini_batch in enumerate(dataloader):
                output = self.forward_backward_batch(data=mini_batch, forward_only=True, post_process_fn=compute_logprobs_fn)
                if mpu.is_pipeline_last_stage(ignore_virtual=True):
                    # only on last rank. It should be on every tp rank
                    values = output['vpreds']
                    values = values.to(torch.float32)
                else:
                    new_batch_size = mini_batch.batch['input_ids'].size(0)
                    new_shape = (new_batch_size,) + attention_mask.shape[1:]
                    values = torch.empty(size=new_shape,
                                         dtype=torch.float32,
                                         device=attention_mask.device)
                all_values.append(values)

            values = torch.concat(all_values, dim=0)
            # each tp ranks should contain the same value
            values = values * attention_mask
            values = values[:, -response_length - 1:-1]
            values = values.contiguous()

            # sync among pp ranks
            torch.distributed.broadcast(tensor=values,
                                        src=mpu.get_pipeline_model_parallel_last_rank(),
                                        group=mpu.get_pipeline_model_parallel_group())

        # add empty cache after each compute
        torch.cuda.empty_cache()

        return values

    def make_minibatch_iterator(self, data: DataProto) -> Iterable[DataProto]:
        select_keys = ['input_ids', 'responses', 'attention_mask', 'position_ids', 'values', 'returns']
        data = data.select(batch_keys=select_keys)
        return data.make_iterator(mini_batch_size=self.config.ppo_mini_batch_size,
                                  epochs=self.config.ppo_epochs,
                                  seed=self.config.data_loader_seed,
                                  dataloader_kwargs={'shuffle': self.config.shuffle})

    def forward_backward_batch(self, data: DataProto, forward_only=False, post_process_fn=None,
                               reuse_router_logits=False, reuse_selected_experts=False):
        mini_batch = data.batch
        # broadcast from last pp rank to all other pp ranks
        broadcast_dict_tensor(mini_batch,
                              src=mpu.get_pipeline_model_parallel_last_rank(),
                              group=mpu.get_pipeline_model_parallel_group())

        mini_batch['attention_mask'] = mini_batch['attention_mask'].to(bool)

        output_router_logits = data.meta_info.get('output_router_logits', False)
        output_selected_experts = data.meta_info.get('output_selected_experts', False)
        mini_batch_size = data.meta_info['mini_batch_size']
        micro_batch_size = data.meta_info['micro_batch_size']
        temperature = data.meta_info['temperature']
        use_dynamic_bsz = data.meta_info['use_dynamic_bsz']
        max_token_len = data.meta_info['max_token_len']

        # split into micro batches
        if use_dynamic_bsz:
            micro_batches, indices = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len, dp_group=mpu.get_data_parallel_group())
        else:
            micro_batches = mini_batch.split(micro_batch_size)

        n_micro_batch = len(micro_batches)

        forward_backward_func = get_forward_backward_func()

        def loss_func(output, data, meta_info):
            if forward_only:
                if post_process_fn is None:
                    return 1.0, {"vpreds": output['logits']}
                else:
                    return 1.0, post_process_fn(output, data)

            responses = data['responses']
            attention_mask = data['attention_mask']
            values = data['values']
            returns = data['returns']
            response_length = responses.size(1)

            eos_mask = attention_mask[:, -response_length:]

            cliprange_value = self.config.cliprange_value

            vpreds = output['logits']  # (bs, sequence_length)
            vpreds = vpreds[:, -response_length - 1:-1].squeeze(-1).contiguous()  # (bsz, response_length)

            vf_loss, vf_clipfrac = core_algos.compute_value_loss(vpreds=vpreds,
                                                                 values=values,
                                                                 returns=returns,
                                                                 eos_mask=eos_mask,
                                                                 cliprange_value=cliprange_value)
            vf_loss = vf_loss * n_micro_batch / (mini_batch_size / len(data))
            stats = {
                'critic/vf_loss': vf_loss.detach().item(),
                'critic/vf_clipfrac': vf_clipfrac.detach().item(),
                'critic/vpred_mean': masked_mean(vpreds, eos_mask).detach().item(),
                "critic/lr": self.critic_optimizer.param_groups[0]['lr'],
            }

            return vf_loss, stats

        def forward_step(batch_iter, model):
            batch = next(batch_iter)
            input_ids = batch['input_ids']
            attention_mask = batch['attention_mask']
            position_ids = batch['position_ids']
            from verl.models.mcore import get_mcore_forward_fn
            forward_fn = get_mcore_forward_fn(self.hf_config)

            output = forward_fn(model,
                                input_ids,
                                attention_mask,
                                position_ids,
                                sequence_parallel=self.tf_config.sequence_parallel,
                                value_model=True)

            return output, partial(loss_func, data=batch, meta_info={})

        # batch should be a list of batches inside micro-batches
        batch_generator = make_batch_generator(micro_batches, vpp_size=len(self.critic_module))

        # TODO: we may use the new schedule instead
        # for flash-attn: (seq_len, batch_size, hidden_size) = (mbs*seq_len, 1, hidden_size)
        losses_reduced = forward_backward_func(
            forward_step_func=forward_step,
            data_iterator=batch_generator,
            model=self.critic_module,
            num_microbatches=n_micro_batch,
            seq_length=max_token_len,
            micro_batch_size=1,
            forward_only=forward_only,
        )
        # loss_reduces contains the stats returned from loss_func
        if forward_only and mpu.is_pipeline_last_stage(ignore_virtual=True):
            # losses_reduced : [{'vpreds':value}, {...}] when forward_only=True
            losses_reduced_gather = {key: [] for key in losses_reduced[0].keys()}
            for metrics_per_micro_batch in losses_reduced:
                for key, val in metrics_per_micro_batch.items():
                    losses_reduced_gather[key].append(val)
            losses_reduced = {key: torch.cat(val, dim=0) for key, val in losses_reduced_gather.items()}
            if use_dynamic_bsz:
                indices_copy = list(itertools.chain.from_iterable(indices))
                revert_indices = torch.tensor(get_reverse_idx(indices_copy), dtype=torch.long)
                losses_reduced = {key: val[revert_indices] for key, val in losses_reduced.items()}
        return losses_reduced

    def update_critic(self, dataloader: Iterable[DataProto]):
        for model in self.critic_module:
            model.train()

        metrics = {}

        for data in dataloader:
            # data = data.batch.to(self.critic_module.device)
            self.critic_optimizer.zero_grad()
            # use use_contiguous_buffers_in_local_ddp and no overlap_dp_param_comm
            for chunk in self.critic_module:
                chunk.zero_grad_buffer()

            metric_micro_batch = self.forward_backward_batch(data)

            update_successful, grad_norm, num_zeros_in_grad = self.critic_optimizer.step()

            if update_successful:
                # allgather already execute in optimizer.step in new megatron
                pass
            else:
                raise NotImplementedError

            grad_metric = {
                'critic/grad_norm': grad_norm,
            }
            append_to_dict(metrics, grad_metric)

            for metric in metric_micro_batch:
                append_to_dict(metrics, metric)  # append the metric from this micro-batch to global metrics.

        self.critic_opt_param_scheduler.step(increment=1)
        # add empty cache after each compute
        torch.cuda.empty_cache()
        return metrics
