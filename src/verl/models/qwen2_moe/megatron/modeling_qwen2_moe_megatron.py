# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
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
""" PyTorch Qwen2Moe model."""

from typing import List, Optional, Tuple, Union
from dataclasses import dataclass, field

from megatron.core import tensor_parallel, parallel_state
from megatron.core import ModelParallelConfig
from transformers.modeling_outputs import ModelOutput, CausalLMOutputWithPast
from transformers.models.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig

from verl.utils.megatron import sequence_parallel as sp_utils
from verl.utils.megatron import tensor_parallel as tp_utils
from verl.models.qwen2.megatron.modeling_qwen2_megatron import ParallelQwen2ModelRmPadPP, ParallelQwen2ForCausalLMRmPadPP
from verl.models.mcore.model_initializer import initialize_flashmoe
from .layers.parallel_decoder import ParallelQwen2MoEDecoderLayerRmPad
import torch
import torch.nn as nn
import flash_moe
from flash_attn.bert_padding import pad_input


@dataclass
class RouterLogitsOutput(ModelOutput):
    router_logits: List[torch.Tensor] = field(default_factory=list)

    def update(self, router_logits, indices, batch_size, sequence_length):
        with torch.no_grad():
            router_logits = pad_input(
                router_logits,
                indices=indices,
                batch=batch_size,
                seqlen=sequence_length
            ) # (micro_bsz, seqlen, num_layers, num_experts)

            sp_size = parallel_state.get_tensor_model_parallel_world_size()
            if sp_size > 1:
                assert router_logits.shape[1] % sp_size == 0, "sequence length must be multiple of tensor_parallel_size"
                sp_rank = parallel_state.get_tensor_model_parallel_rank()
                router_logits = torch.chunk(router_logits, chunks=sp_size, dim=1)[sp_rank] # (micro_bsz, seqlen/sp, num_layers, num_experts)
            self.router_logits.append(router_logits.to('cpu'))

    def clear(self):
        self.router_logits = []

@dataclass
class SelectedExpertsOutput(ModelOutput):
    selected_experts: List[torch.Tensor] = field(default_factory=list)

    def update(self, selected_experts, indices, batch_size, sequence_length):
        with torch.no_grad():
            selected_experts = pad_input(
                selected_experts,
                indices=indices,
                batch=batch_size,
                seqlen=sequence_length
            ) # (micro_bsz, seqlen, num_layers, topk_experts)
            
            sp_size = parallel_state.get_tensor_model_parallel_world_size()
            if sp_size > 1:
                assert selected_experts.shape[1] % sp_size == 0, "sequence length must be multiple of tensor_parallel_size"
                sp_rank = parallel_state.get_tensor_model_parallel_rank()
                selected_experts = torch.chunk(selected_experts, chunks=sp_size, dim=1)[sp_rank] # (micro_bsz, seqlen/sp, num_layers, topk_experts)
            self.selected_experts.append(selected_experts.to('cpu'))

    def clear(self):
        self.selected_experts = []


class ParallelQwen2MoEModelRmPadPP(ParallelQwen2ModelRmPadPP):
    """
    Transformer decoder consisting of *config.num_hidden_layers* layers. Each layer is a [`Qwen2DecoderLayer`]
    This model definition supports pipeline parallelism. To support pp and vpp,
    - This model only contains layer in this pp stage and vpp chunk
    - When calling get_model in Megatron, this rank will instantiate all the vpp chunks in this pp.
    Args:
        config: Qwen2MoeConfig
    """

    def __init__(self, config: Qwen2MoeConfig, megatron_config: ModelParallelConfig, pre_process, post_process):
        super().__init__(config, megatron_config, pre_process, post_process)

        layers = []
        for i in range(self.num_layer_this_model):
            layer = ParallelQwen2MoEDecoderLayerRmPad(config, megatron_config, layer_idx=i)
            layers.append(layer)

        self.layers = nn.ModuleList(layers)

    def _checkpointed_forward(
            self,
            hidden_states: torch.Tensor,
            indices: torch.Tensor,
            cu_seqlens: torch.Tensor,
            max_seqlen_in_batch: torch.Tensor,
            past_router_logits: Optional[Tuple[torch.Tensor]] = None,
            past_selected_experts: Optional[Tuple[torch.Tensor]] = None,
            output_router_logits: bool = False,
            output_selected_experts: bool = False,
    ):
        """Forward method with activation checkpointing."""
        def custom(start: int, end: int):
            def custom_forward(
                    hidden_states,
                    indices,
                    cu_seqlens,
                    max_seqlen_in_batch,
                    past_router_logits,
                    past_selected_experts,
            ):
                all_router_logits = () if output_router_logits else None
                all_selected_experts = () if output_selected_experts else None
                for index in range(start, end):
                    layer = self.layers[index]
                    hidden_states, cur_router_logits, cur_selected_experts = layer(
                        hidden_states=hidden_states,
                        indices=indices,
                        cu_seqlens=cu_seqlens,
                        max_seqlen_in_batch=max_seqlen_in_batch,
                        past_router_logits=past_router_logits[..., index, :] if past_router_logits is not None else None,
                        past_selected_experts=past_selected_experts[..., index, :] if past_selected_experts is not None else None,
                    )
                    if output_router_logits:
                        all_router_logits += (cur_router_logits,) # (total_nnz, n_experts)
                    if output_selected_experts:
                        all_selected_experts += (cur_selected_experts,) # (total_nnz, topk_experts)
                if output_router_logits:
                    all_router_logits = torch.cat([logits.unsqueeze(1) for logits in all_router_logits], dim=1) # (total_nnz, n_layer, n_experts)
                if output_selected_experts:
                    all_selected_experts = torch.cat([experts.unsqueeze(1) for experts in all_selected_experts], dim=1) # (total_nnz, n_layer, topk_experts)
                return hidden_states, all_router_logits, all_selected_experts
            return custom_forward

        # Uniformly divide the total number of Transformer layers and checkpoint
        # the input activation of each divided chunk.
        # A method to further reduce memory usage reducing checkpoints.
        l = 0
        all_router_logits = () if output_router_logits else None
        all_selected_experts = () if output_selected_experts else None
        while l < self.num_layers_per_pipeline_rank:
            hidden_states, cur_router_logits, cur_selected_experts = tensor_parallel.checkpoint(
                custom(l, l + self.megatron_config.recompute_num_layers),
                False,
                hidden_states,
                indices,
                cu_seqlens,
                max_seqlen_in_batch,
                past_router_logits,
                past_selected_experts,
            )
            if output_router_logits:
                all_router_logits += (cur_router_logits,)
            if output_selected_experts:
                all_selected_experts += (cur_selected_experts,)
            l += self.megatron_config.recompute_num_layers
        if output_router_logits:
            all_router_logits = torch.cat(all_router_logits, dim=1) # (total_nnz, n_layer, n_experts)
        if output_selected_experts:
            all_selected_experts = torch.cat(all_selected_experts, dim=1) # (total_nnz, n_layer, topk_experts)
        return hidden_states, all_router_logits, all_selected_experts


    def forward(self,
                input_ids: torch.Tensor,
                indices: torch.Tensor = None,
                cu_seqlens: int = None,
                max_seqlen_in_batch: torch.Tensor = None,
                past_router_logits: Optional[Tuple[torch.Tensor]] = None,
                past_selected_experts: Optional[Tuple[torch.Tensor]] = None,
                output_router_logits: bool = False,
                output_selected_experts: bool = False,
                **kwargs) -> Union[Tuple, CausalLMOutputWithPast]:
        """

        Args:
            input_ids: input ids. shape (1, totol_nnz)
            position_ids: position ids. shape (batch_size, seq_length)

        Returns:

        """
        if self.pre_process:
            inputs_embeds = self.embed_tokens(input_ids)  # (1, total_nnz) -> (1, total_nnz, hidden_size)

            # vocab parallel embedding will not do sequence parallel reduce-scatter in open source megatron
            # so need to deal with it by handle here:
            # (1, total_nnz, hidden_size) -> (total_nnz, 1, hidden_size) -> (total_nnz // sp, 1, hidden_size)
            inputs_embeds = inputs_embeds.transpose(0, 1)
            if self.megatron_config.sequence_parallel:
                inputs_embeds = tensor_parallel.scatter_to_sequence_parallel_region(inputs_embeds)

            hidden_states = inputs_embeds
        else:
            # self.hidden_states should be passed by Megatron
            hidden_states = self.input_tensor

        if self.megatron_config.enable_gradient_checkpointing \
                and self.megatron_config.recompute_num_layers \
                and self.training:
            hidden_states, all_router_logits, all_selected_experts = self._checkpointed_forward(
                hidden_states=hidden_states,
                indices=indices,
                cu_seqlens=cu_seqlens,
                max_seqlen_in_batch=max_seqlen_in_batch,
                past_router_logits=past_router_logits,
                past_selected_experts=past_selected_experts,
                output_router_logits=output_router_logits,
                output_selected_experts=output_selected_experts,
            )
        else:
            all_router_logits = () if output_router_logits else None
            all_selected_experts = () if output_selected_experts else None
            for idx, decoder_layer in enumerate(self.layers):
                hidden_states, cur_router_logits, cur_selected_experts = decoder_layer(hidden_states,
                        indices=indices,
                        cu_seqlens=cu_seqlens,
                        max_seqlen_in_batch=max_seqlen_in_batch,
                        past_router_logits=past_router_logits[..., idx, :] if past_router_logits is not None else None,
                        past_selected_experts=past_selected_experts[..., idx, :] if past_selected_experts is not None else None,)

                if output_router_logits:
                    all_router_logits += (cur_router_logits,) # (total_nnz, n_experts)
                if output_selected_experts:
                    all_selected_experts += (cur_selected_experts,) # (total_nnz, topk_experts)
            if output_router_logits:
                all_router_logits = torch.cat([logits.unsqueeze(1) for logits in all_router_logits], dim=1) # (total_nnz, n_layer, n_experts)
            if output_selected_experts:
                all_selected_experts = torch.cat([experts.unsqueeze(1) for experts in all_selected_experts], dim=1) # (total_nnz, n_layer, topk_experts)
        if self.post_process:
            hidden_states = self.norm(hidden_states)

        return hidden_states, all_router_logits, all_selected_experts


class ParallelQwen2MoEForCausalLMRmPadPP(ParallelQwen2ForCausalLMRmPadPP):

    def __init__(self, config: Qwen2MoeConfig, megatron_config: ModelParallelConfig, pre_process, post_process,
                 share_embeddings_and_output_weights):
        super().__init__(config, megatron_config, pre_process, post_process, share_embeddings_and_output_weights)
        self.model = ParallelQwen2MoEModelRmPadPP(config,
                                                  megatron_config=megatron_config,
                                                  pre_process=pre_process,
                                                  post_process=post_process)
        initialize_flashmoe(config, megatron_config)

        self.router_logits_output = RouterLogitsOutput() # auto-collect all micro-batch router logits
        self.selected_experts_output = SelectedExpertsOutput() # auto-collect all micro-batch selected experts

    def forward(
        self,
        input_ids,
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
        past_router_logits: Optional[Tuple[torch.Tensor]] = None,
        past_selected_experts: Optional[Tuple[torch.Tensor]] = None,
        batch_size: int = None,
        sequence_length: int = None,
        output_router_logits: bool = False,
        output_selected_experts: bool = False,
        **kwargs
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            past_router_logits (`torch.Tensor` of shape `(batch_size, sequence_length, num_layers, num_routers)`).
            past_selected_experts (`torch.Tensor` of shape `(batch_size, sequence_length, num_layers, topk_experts)`).
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:
        ```"""
        with torch.no_grad():
            max_seqlen_in_batch = torch.tensor(max_seqlen_in_batch)

        # pad input_ids to multiple of tp for all tp ranks
        # (total_nnz, 1) -> (total_nnz_pad, 1)
        if self.megatron_config.sequence_parallel:
            input_ids = sp_utils.pad_to_sequence_parallel(input_ids)
            if past_router_logits is not None:
                _, total_nnz, num_layers, num_experts = past_router_logits.shape
                past_router_logits = sp_utils.pad_to_sequence_parallel(past_router_logits.reshape(total_nnz, -1)) # (total_nnz_pad, -1)
                sp_size = parallel_state.get_tensor_model_parallel_world_size()
                sp_rank = parallel_state.get_tensor_model_parallel_rank()
                past_router_logits = torch.chunk(past_router_logits, chunks=sp_size, dim=0)[sp_rank] # (total_nnz_pad // sp, -1)
                past_router_logits = past_router_logits.reshape(1, -1, num_layers, num_experts)
            if past_selected_experts is not None:
                _, total_nnz, num_layers, topk_experts = past_selected_experts.shape
                past_selected_experts = sp_utils.pad_to_sequence_parallel(past_selected_experts.reshape(total_nnz, -1))
                sp_size = parallel_state.get_tensor_model_parallel_world_size()
                sp_rank = parallel_state.get_tensor_model_parallel_rank()
                past_selected_experts = torch.chunk(past_selected_experts, chunks=sp_size, dim=0)[sp_rank] # (total_nnz_pad // sp, -1)
                past_selected_experts = past_selected_experts.reshape(1, -1, num_layers, topk_experts)

        # (total_nnz_pad, 1) -> (1, total_nnz_pad)
        input_ids = input_ids.transpose(0, 1)

        outputs, all_router_logits, all_selected_experts = self.model(input_ids=input_ids,
                                                indices=indices,
                                                cu_seqlens=cu_seqlens,
                                                max_seqlen_in_batch=max_seqlen_in_batch,
                                                past_router_logits=past_router_logits,
                                                past_selected_experts=past_selected_experts,
                                                output_router_logits=output_router_logits,
                                                output_selected_experts=output_selected_experts,
                                                **kwargs)

        if output_router_logits:
            # remove padding from sequence parallel
            if self.megatron_config.sequence_parallel:
                all_router_logits = tensor_parallel.gather_from_sequence_parallel_region(all_router_logits, tensor_parallel_output_grad=False)
                total_nnz = cu_seqlens[-1]
                all_router_logits = all_router_logits[:total_nnz]  # (total_nnz_padded)

            self.router_logits_output.update(
                router_logits=all_router_logits,
                indices=indices,
                batch_size=batch_size,
                sequence_length=sequence_length,
            )
        
        if output_selected_experts:
            # remove padding from sequence parallel
            if self.megatron_config.sequence_parallel:
                all_selected_experts = tensor_parallel.gather_from_sequence_parallel_region(all_selected_experts, tensor_parallel_output_grad=False)
                total_nnz = cu_seqlens[-1]
                all_selected_experts = all_selected_experts[:total_nnz] # (total_nnz_padded)
                
            self.selected_experts_output.update(
                selected_experts=all_selected_experts,
                indices=indices,
                batch_size=batch_size,
                sequence_length=sequence_length,
            )

        if self.post_process:
            hidden_states = outputs
            # (total_nnz_pad // tp, 1, hidden_size) -> (total_nnz_pad, 1, vocab_size // tp)
            logits = self._forward_head(hidden_states)

            # remove padding from sequence parallel
            # (total_nnz_pad, 1, vocab_size // tp) -> (total_nnz, 1, vocab_size // tp)
            if self.megatron_config.sequence_parallel:
                total_nnz = cu_seqlens[-1]
                logits = logits[:total_nnz]  # (total_nnz_padded)

            return CausalLMOutputWithPast(
                loss=None,
                logits=logits,
                past_key_values=None,
                hidden_states=None,
                attentions=None,
            )
        else:
            return outputs

class ParallelQwen2MoEForValueRmPadPP(ParallelQwen2MoEForCausalLMRmPadPP):

    def _init_head(self, config):
        column_kwargs = tp_utils.get_default_kwargs_for_column_parallel_linear()
        if self.megatron_config is not None:
            assert column_kwargs.get('config', False), 'must have ModelParallelConfig'
            tp_utils.update_kwargs_with_config(column_kwargs, self.megatron_config)
        self.lm_head = nn.Linear(in_features=config.hidden_size, out_features=1, bias=False)
        # lm_head is effectively the same as sequence parallel
        sp_utils.mark_parameter_as_sequence_parallel(self.lm_head.weight)

    def _forward_head(self, hidden_states):
        logits = self.lm_head(hidden_states)  # (total_nnz_padded // tp, 1, 1)
        logits = logits.float()
        if self.megatron_config.sequence_parallel:
            logits = tensor_parallel.gather_from_sequence_parallel_region(logits, tensor_parallel_output_grad=False)
        return logits

    def forward(
        self,
        input_ids,
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        output = super().forward(
            input_ids=input_ids, 
            indices=indices, 
            cu_seqlens=cu_seqlens, 
            max_seqlen_in_batch=max_seqlen_in_batch
        )
        if self.post_process:
            output.logits = torch.squeeze(output.logits, dim=-1)
            return output
        else:
            return output
