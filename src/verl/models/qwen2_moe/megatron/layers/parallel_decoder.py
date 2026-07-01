from typing import Optional, Tuple
from verl.models.qwen2.megatron.layers import ParallelQwen2MLP, ParallelQwen2DecoderLayerRmPad
from verl.utils.megatron_utils import TransformerConfig, convert_config
from megatron.core import ModelParallelConfig
from megatron.core import tensor_parallel
from transformers.models.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig
import torch
import torch.nn as nn
import torch.nn.functional as F
from .parallel_mlp import ParallelQwen2MoEMLP
import flash_moe
from megatron.core import parallel_state as mpu
from verl.utils.megatron import sequence_parallel as sp_utils


class ParallelQwen2MoESparseMoeBlock(nn.Module):

    def __init__(self, config, megatron_config: ModelParallelConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob

        # gating
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.megatron_config = megatron_config
        if megatron_config.sequence_parallel:
            sp_utils.mark_parameter_as_sequence_parallel(self.gate.weight)

        self._init_experts(config, megatron_config)

        if config.shared_expert_intermediate_size > 0:
            self.shared_expert = ParallelQwen2MoEMLP(config,
                                                     intermediate_size=config.shared_expert_intermediate_size,
                                                     megatron_config=megatron_config)
            self.shared_expert_gate = torch.nn.Linear(config.hidden_size, 1, bias=False)
            if megatron_config.sequence_parallel:
                sp_utils.mark_parameter_as_sequence_parallel(self.shared_expert_gate.weight)
            self.use_shared_expert = True
        else:
            self.use_shared_expert = False

        self.options = flash_moe.nn.MixtureOfExpertsOptions(
            w2_is_transposed=False,
            fuse_gradient_accumulation=False,
            use_interleaved_expert_parallel=False,
            recompute_activations=False,
            offload_activations=False,
            offload_context=None,
            offload_handle=None,
            reload_handle=None,
        )
    
    def _init_experts(self, config, megatron_config: ModelParallelConfig):
        ep_size = mpu.get_expert_model_parallel_world_size()
        assert config.num_experts % ep_size == 0, "num_experts must be divisible by expert_model_parallel_size"
        num_local_experts = config.num_experts // ep_size

        gate_up_intermediate_size = num_local_experts * config.moe_intermediate_size * 2

        down_intermediate_size = num_local_experts * config.moe_intermediate_size

        self.experts_gate_up_weights = nn.Parameter(
            torch.empty(gate_up_intermediate_size, config.hidden_size))
        self.experts_down_weights = nn.Parameter(
            torch.empty(down_intermediate_size, config.hidden_size))
        
        expert_parallel = ep_size > 1
        setattr(self.experts_gate_up_weights, 'allreduce', not expert_parallel)
        setattr(self.experts_down_weights, 'allreduce', not expert_parallel)

    def forward(self, hidden_states: torch.Tensor, past_router_logits: Optional[torch.Tensor] = None,
                past_selected_experts: Optional[torch.Tensor] = None, total_nnz = None) -> torch.Tensor:
        """ """
        assert past_router_logits is None or past_selected_experts is None, \
            "past_router_logits and past_selected_experts cannot be both enabled"
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        sp_world_size = mpu.get_tensor_model_parallel_world_size()
        if total_nnz % sp_world_size == 0:
            pad_size = 0
        else:
            pad_size = sp_world_size - total_nnz % sp_world_size
        
        # router_logits: (total_nnz, n_experts)
        if past_router_logits is None:
            router_logits = self.gate(hidden_states)
            # make router_logits consist with pad value
            if mpu.get_tensor_model_parallel_rank() == sp_world_size - 1 and pad_size > 0:
                pad_mask = torch.ones_like(router_logits, dtype=router_logits.dtype, 
                                           device=router_logits.device)
                pad_mask[-pad_size:, :] = 0
                router_logits = router_logits * pad_mask
        else:
            router_logits = past_router_logits.view(-1, self.num_experts)
            assert hidden_states.size(0) == router_logits.size(0)
            
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        if past_selected_experts is None:
            routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
            if mpu.get_tensor_model_parallel_rank() == sp_world_size - 1 and pad_size > 0:
                pad_mask = torch.ones_like(selected_experts, dtype=selected_experts.dtype,
                                           device=selected_experts.device)
                pad_mask[-pad_size:, :] = 0
                selected_experts = selected_experts * pad_mask
        else:
            # 此时past_router_logits一定是None，因此这里的routing_weights是由实时的router_logits计算出来的
            selected_experts = past_selected_experts.view(-1, self.top_k)
            assert hidden_states.size(0) == selected_experts.size(0)
            routing_weights = torch.gather(routing_weights, dim=1, index=selected_experts)

        if self.norm_topk_prob:
            routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        # we cast back to the input dtype
        routing_weights = routing_weights.to(hidden_states.dtype)

        def apply_moe(
            hidden_states,
            selected_experts,
            routing_weights
        ):
            final_hidden_states = flash_moe.nn.functional.mixture_of_experts(
                features=hidden_states,
                indices=selected_experts,
                scores=routing_weights,
                w1=self.experts_gate_up_weights,
                w2=self.experts_down_weights,
                shared_w1=self.shared_expert.gate_up_proj.weight if self.use_shared_expert else None,
                shared_w2=self.shared_expert.down_proj.weight if self.use_shared_expert else None,
                shared_gate_w=self.shared_expert_gate.weight if self.use_shared_expert else None,
                options=self.options,
            )
            return final_hidden_states

        if self.megatron_config.enable_gradient_checkpointing \
                and self.megatron_config.moe_layer_recompute \
                and self.training:
            final_hidden_states = tensor_parallel.checkpoint(
                apply_moe,
                False,
                hidden_states,
                selected_experts,
                routing_weights
            )
        else:
            final_hidden_states = apply_moe(hidden_states, selected_experts, routing_weights)

        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)

        return final_hidden_states, router_logits, selected_experts


class ParallelQwen2MoEDecoderLayerRmPad(ParallelQwen2DecoderLayerRmPad):

    def __init__(self, config: Qwen2MoeConfig, megatron_config: ModelParallelConfig, layer_idx: int):
        super().__init__(config, megatron_config)

        if (layer_idx not in config.mlp_only_layers) and (config.num_experts > 0 and
                                                          (layer_idx + 1) % config.decoder_sparse_step == 0):
            self.mlp = ParallelQwen2MoESparseMoeBlock(config, megatron_config)
        else:
            self.mlp = ParallelQwen2MLP(config, intermediate_size=config.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_router_logits: Optional[Tuple[torch.Tensor]] = None,
        past_selected_experts: Optional[Tuple[torch.Tensor]] = None,
        indices: torch.Tensor = None,
        cu_seqlens: torch.Tensor = None,
        max_seqlen_in_batch: torch.Tensor = None,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        # (total_nnz // sp, 1, hidden_size)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        # (total_nnz // sp, 1, hidden_size) -> all-gather (total_nnz, 1, hidden_size)
        # -> col + row -> reduce-scatter -> (total_nnz // sp, 1, hidden_size)
        hidden_states = self.self_attn(hidden_states=hidden_states,
                                       indices=indices,
                                       cu_seqlens=cu_seqlens,
                                       max_seqlen_in_batch=max_seqlen_in_batch)

        hidden_states = residual + hidden_states

        # Fully Connected
        # shape changes same as attn
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, past_router_logits=past_router_logits,
                                 past_selected_experts=past_selected_experts,
                                 total_nnz=cu_seqlens[-1])
        if isinstance(hidden_states, tuple):
            hidden_states, router_logits, selected_experts = hidden_states
        else:
            router_logits = None
            selected_experts = None
        hidden_states = residual + hidden_states

        outputs = hidden_states

        return outputs, router_logits, selected_experts
