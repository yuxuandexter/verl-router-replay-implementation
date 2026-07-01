# Copyright 2023-2024 SGLang Team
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
# ==============================================================================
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

from __future__ import annotations

import logging
import os
import random
from contextlib import contextmanager
from typing import TYPE_CHECKING, List
from pprint import pprint

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.nn.utils.rnn import pad_sequence
from omegaconf import DictConfig
from sglang.srt.server_args import ServerArgs
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils import broadcast_pyobj

try:
    from sglang.srt.utils import get_ip
    from sglang.srt.patch_torch import monkey_patch_torch_reductions
except ImportError:
    from sglang.srt.utils import get_local_ip_by_remote as get_ip
    from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

from tensordict import TensorDict

from verl import DataProto

from verl.utils.rrr_utils import extract_routed_experts_from_meta_info, pad_rollout_returned_experts_centered
from verl.utils.net_utils import is_ipv6, get_free_port
from verl.utils.torch_functional import get_response_mask, pad_sequence_to_length
from verl.utils.pr_utils import run_async_generator
from verl.utils.py_functional import to_numpy_object_array
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.sglang_rollout.sglang_server import SGLangServer
from verl.utils.debug import log_gpu_memory_usage
from verl.utils.megatron_utils import (
    offload_nccl_communicator,
    load_nccl_communicator,
)
import copy
from typing import AsyncGenerator, Generator, TypeVar
import asyncio

if TYPE_CHECKING:
    from torch import nn

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


# NOTE(sgm): add for verl. We can optimize it by making the dataloader yield List[int] without padding.
def _pre_process_inputs(pad_token_id, prompt_token_ids: torch.Tensor) -> List[int]:
    # remove the left padding in the prompt token_id
    # pad_token_id = self.llm_engine.tokenizer.pad_token_id if self.llm_engine.tokenizer.pad_token_id is not None else self.llm_engine.tokenizer.eos_token_id
    non_pad_index = torch.nonzero(prompt_token_ids != pad_token_id, as_tuple=False)[0][0]
    token_ids = prompt_token_ids[non_pad_index:].tolist()
    return token_ids


# NOTE(linjunrong): adhoc
def _post_process_outputs(tokenizer, output, config, uids, global_step, validate, tp_rank, hf_config):

    def _map_each_response(resp, uid):
        log_probs = []
        output_token_ids = []

        for log_prob, token_ids, _ in resp["meta_info"]["output_token_logprobs"]:
            log_probs.append(log_prob)
            output_token_ids.append(token_ids)
        
        log_probs = torch.tensor(log_probs)
        output_token_ids = torch.tensor(output_token_ids)
        if "routed_experts" in resp["meta_info"] and not validate and tp_rank == 0:
            reconstructed_array = extract_routed_experts_from_meta_info(resp)
            if hasattr(hf_config, "text_config"):
                num_layers = hf_config.text_config.num_hidden_layers
                num_experts_per_tok = hf_config.text_config.num_experts_per_tok
            else:
                num_layers = hf_config.num_hidden_layers
                num_experts_per_tok = hf_config.num_experts_per_tok
            # [seq_len-1, num_layers, topk]
            rollout_selected_experts_np = reconstructed_array.astype(np.int16).reshape(-1, num_layers, num_experts_per_tok)
            rollout_selected_experts = torch.from_numpy(rollout_selected_experts_np)
            rollout_selected_experts = pad_rollout_returned_experts_centered(rollout_selected_experts, len(output_token_ids), config.prompt_length, config.response_length)
            save_dir = f"{config.select_expert_save_dir}/global_step_{global_step}/{uid}"
            os.makedirs(save_dir, exist_ok=True)
            torch.save(rollout_selected_experts, f"{save_dir}/ids.pt")
        return output_token_ids, log_probs

    out_map = map(lambda x, y: _map_each_response(x, y), output, uids)
    batched_output_token_ids = []
    batched_logprobs = []
    for output_token_ids, log_probs in out_map:
        batched_output_token_ids.append(output_token_ids)
        batched_logprobs.append(log_probs)
    pad_token_id = (tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    batched_output_token_ids = pad_sequence(batched_output_token_ids, batch_first=True, padding_value=pad_token_id)
    if len(batched_logprobs) > 0:
        batched_logprobs = pad_sequence(batched_logprobs, batch_first=True, padding_value=0)

    return batched_output_token_ids, batched_logprobs



class SGLangRollout(BaseRollout):

    def __init__(
        self,
        actor_module: nn.Module | str,
        config: DictConfig,
        tokenizer,
        model_hf_config,
        device_mesh=None,
        sleep_after_init=True,
        use_server=False,
        **kwargs,
    ):
        """A SGLang rollout. It requires the module is supported by the SGLang.

        Args:
            actor_module: module here follows huggingface APIs
            config: DictConfig
            tokenizer: the task/model tokenizer
            model_hf_config: the huggingface config to initiallize the generating model in SGLang
            **kwargs: train_tp, for Megatron Backend to initialize hybrid engine (zero redundancy) process group
        """
        super().__init__()
        self.model_name = config.get("served_model_name", "qwen")

        self.config = config
        self._device_mesh_cpu = device_mesh
        self.model_hf_config = model_hf_config
        os.environ.setdefault("SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK", "true")

        model_hf_config = model_hf_config.get_text_config()

        assert not (not config.enforce_eager and
                    config.free_cache_engine), "disable CUDA graph (enforce_eager = False) if free cache engine"

        self.tensor_parallel_size = self.config.get("tensor_model_parallel_size", 1)
        assert (self.tensor_parallel_size <= torch.distributed.get_world_size()
               ), "tensor parallel size should be less than or equal to the world size"

        assert (model_hf_config.max_position_embeddings >= config.prompt_length +
                config.response_length), "model context length should be greater than total sequence length"

        tp_size = self.tensor_parallel_size
        world_size = int(os.getenv("WORLD_SIZE", "-1"))

        if self._device_mesh_cpu is None:
            # init device mesh
            device_mesh_kwargs = dict(
                mesh_shape=(world_size // tp_size, tp_size, 1),
                mesh_dim_names=["dp", "tp", "pp"],
            )
            self._device_mesh_cpu = init_device_mesh("cpu", **device_mesh_kwargs)

        self._rank = self._device_mesh_cpu.get_rank()
        self._tp_rank = self._device_mesh_cpu["tp"].get_local_rank()
        self._tp_size = self._device_mesh_cpu["tp"].size()

        # get tp_rank of this process in this tp group
        visible_devices = [None] * self._device_mesh_cpu.size(1)

        torch.distributed.all_gather_object(visible_devices, os.environ["CUDA_VISIBLE_DEVICES"], self._device_mesh_cpu.get_group("tp"))
        self.visible_devices_set = set(",".join(visible_devices).split(","))
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(sorted(list(self.visible_devices_set)))

        load_format = 'dummy' if config.load_format.startswith('dummy') else config.load_format
        nnodes = -(-tp_size // len(self.visible_devices_set))
        tp_size_per_node = self._tp_size // nnodes
        node_rank = self._tp_rank // tp_size_per_node
        first_rank_in_node = self._tp_rank % tp_size_per_node == 0

        if nnodes > 1:
            start_port = random.randint(20000, 30000)
        else:
            # for multi engine with dp within node, keep 1000 range
            start_port = 20000 + (self._device_mesh_cpu["dp"].get_local_rank() % (8 // self._tp_size)) * 1000

        # each engine in node use its own port and nccl port
        port = get_free_port(start_port=start_port)
        start_port = port + 1
        nccl_port = get_free_port(start_port=start_port)
        start_port = nccl_port + 1
        # sglang need 6 + dp_size free port
        addr_port = get_free_port(start_port=start_port, consecutive=6 + self.config.data_parallel_size)
        ip = get_ip()
        # sync ip and addr_port. when enable_dp_attention, all use tp0's dist_init_addr
        [ip, addr_port] = broadcast_pyobj(
            [ip, addr_port],
            rank=self._rank,
            dist_group=self._device_mesh_cpu.get_group("tp"),
            src=self._device_mesh_cpu["tp"].mesh[0].item(),
            force_cpu_device=False,
        )
        if nnodes == 1 and self.config.data_parallel_size == 1:
            dist_init_addr = None
        else:
            dist_init_addr = f"[{ip}]:{addr_port}" if is_ipv6(ip) else f"{ip}:{addr_port}"

        max_num_batched_tokens = self.config.get('max_num_batched_tokens', 8192)
        max_num_seqs = self.config.get('max_num_seqs', 512)
        if self.config.enable_deepep_moe:
            if "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK" not in os.environ:
                os.environ["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK"] = "256"
            max_num_batched_tokens = min(max_num_batched_tokens, 128 * self._tp_size)
            max_num_seqs = min(max_num_seqs, 128 * self._tp_size)
            deepmoe_kwargs = {
                "deepep_mode": self.config.deepep_mode,
                "ep_num_redundant_experts": self.config.ep_num_redundant_experts,
                "ep_dispatch_algorithm": self.config.ep_dispatch_algorithm,
                "moe_dense_tp_size": 1,
                "enable_eplb": self.config.enable_eplb,
                "eplb_algorithm": self.config.eplb_algorithm,
                "eplb_rebalance_num_iterations": self.config.eplb_rebalance_num_iterations,
                "expert_distribution_recorder_buffer_size": self.config.expert_distribution_recorder_buffer_size,
                "expert_distribution_recorder_mode": self.config.expert_distribution_recorder_mode,
                "enable_expert_distribution_metrics": self.config.enable_expert_distribution_metrics,
                "enable_two_batch_overlap": self.config.enable_two_batch_overlap,
                "init_expert_location": self.config.init_expert_location,
            }

            from importlib.metadata import version
            from packaging import version as vs

            if vs.parse(version("sglang")) >= vs.parse("0.5.3"):
                deepmoe_kwargs["moe_a2a_backend"] = "deepep"
            else:
                deepmoe_kwargs["enable_deepep_moe"] = True
        else:
            deepmoe_kwargs = {}

        if self.config.enable_mtp:
            print("TONGYI: mtp supports 'NEXTN' only and speculative_eagle_topk always equal to '1'.")
            mtp_kwargs = {
                "speculative_algorithm": "NEXTN",
                "speculative_num_steps": self.config.speculative_num_steps,
                "speculative_eagle_topk": 1,
                "speculative_num_draft_tokens": self.config.speculative_num_draft_tokens,
            }
        else:
            mtp_kwargs = {}

        if self.config.get("enable_fp32_lm_head", False):
            lmhead_kwargs = {
                "enable_fp32_lm_head": self.config.get("enable_fp32_lm_head", False),
            }
        else:
            lmhead_kwargs = {}
        if self.config.get("enable_return_routed_experts", False):
            expert_kwargs = {
                "enable_return_routed_experts": self.config.enable_return_routed_experts,
            }
        else:
            expert_kwargs = {}

        if self.config.enable_eagle:
            assert not self.config.enable_mtp, "For SPS, mtp and eagle are not compatible."
            eagle_kwargs = {
                "speculative_algorithm": "EAGLE3",
                "speculative_draft_model_path": self.config.speculative_draft_model_path,
                "speculative_num_steps": self.config.speculative_num_steps,
                "speculative_eagle_topk": 1,
                "speculative_num_draft_tokens": self.config.speculative_num_draft_tokens,
                "speculative_load_format": "auto",
            }
        else:
            eagle_kwargs = {}

        monkey_patch_torch_reductions()
        if first_rank_in_node:
            extra_kwargs = self.config.get('sgl_kwargs', {})
            server_args = ServerArgs(
                model_path=actor_module,
                tokenizer_path=self.config.get('tokenizer_path', None),
                dtype=self.config.dtype,
                served_model_name=self.model_name,
                host=get_ip(),
                mem_fraction_static=self.config.gpu_memory_utilization,
                enable_memory_saver=True,
                load_format=load_format,
                dist_init_addr=dist_init_addr,
                tp_size=self._tp_size,
                dp_size=self.config.data_parallel_size,
                ep_size=self.config.get('expert_parallel_size', 1),
                enable_dp_attention=self.config.data_parallel_size > 1,
                enable_dp_lm_head=self.config.data_parallel_size > 1,
                attention_backend=self.config.attention_backend,
                sampling_backend=self.config.sampling_backend,
                nnodes=nnodes,
                node_rank=node_rank,
                port=port,
                nccl_port=nccl_port,
                dist_timeout=3600,
                context_length=self.config.get('context_length', None),
                tool_call_parser=self.config.get('tool_call_parser', None),
                grammar_backend=self.config.get('grammar_backend', 'outlines'),
                log_level="error" if self.config.disable_log_stats else "info",
                max_running_requests=max_num_seqs,
                chunked_prefill_size=max_num_batched_tokens,
                enable_torch_compile=self.config.torch_compile,
                num_continuous_decode_steps=self.config.num_scheduler_steps,
                random_seed=self._device_mesh_cpu["dp"].get_local_rank() + 1000,
                disable_cuda_graph=self.config.get('disable_cuda_graph', False),
                disable_overlap_schedule=self.config.get('disable_overlap_schedule', False),
                disable_outlines_disk_cache=True,

                # support for qwen3hybridmoe
                disable_radix_cache=self.config.get('disable_radix_cache', False),
                **deepmoe_kwargs,
                **mtp_kwargs,
                **lmhead_kwargs,
                **expert_kwargs,
                **eagle_kwargs,
                **extra_kwargs,
            )
            if dist.get_rank() == 0:
                pprint(f"sglang server_args: {server_args}")
            if use_server:
                self.inference_engine = SGLangServer(server_args=server_args)
            else:
                os.environ["SGLANG_BLOCK_NONZERO_RANK_CHILDREN"] = "0"
                self.inference_engine = Engine(server_args=server_args)
        else:
            self.inference_engine = None

        if self._tp_rank == 0 and use_server:
            self.base_url = self.inference_engine.server_args.url()
        else:
            self.base_url = None

        if sleep_after_init and self._tp_rank == 0:
            self.inference_engine.release_memory_occupation()


        kwargs = dict(n=1,
                      max_new_tokens=config.response_length,
                      presence_penalty=0.0,
                      frequency_penalty=0.0,
                      repetition_penalty=1.0)
        # supporting adding any sampling params from the config file
        for k in config.keys():
            if hasattr(SamplingParams(), str(k)):
                kwargs[k] = config.get(k)
        print(f"kwargs: {kwargs}")
        self.sampling_params = kwargs

        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id

    @contextmanager
    def update_sampling_params(self, **kwargs):
        # update sampling params
        old_sampling_params_args = {}
        if kwargs:
            for key, value in kwargs.items():
                if key in self.sampling_params:
                    old_value = self.sampling_params[key]
                    old_sampling_params_args[key] = old_value
                    self.sampling_params[key] = value
        yield
        # roll back to previous sampling params
        # if len(old_sampling_params_args):
        for key, value in old_sampling_params_args.items():
            self.sampling_params[key] = value

    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        idx = prompts.batch["input_ids"]  # (bs, prompt_length)
        # left-padded attention_mask
        attention_mask = prompts.batch["attention_mask"]
        position_ids = prompts.batch["position_ids"]

        # used to construct attention_mask
        eos_token_id = prompts.meta_info["eos_token_id"]
        global_step = prompts.meta_info["global_step"]

        batch_size = idx.size(0)

        # Extract non-tensor data
        non_tensor_batch = prompts.non_tensor_batch
        if "processor_output" in non_tensor_batch:
            sglang_inputs = []
            for processor_output in non_tensor_batch.pop("processor_output"):
                prompt_with_image = len(processor_output.get('pixel_values', [])) > 0
                sglang_inputs.append(
                    {
                        "prompt_token_ids": processor_output["input_ids"][0].detach().tolist(),
                        "image_data": dict(processor_output, format="processor_output") if prompt_with_image else None,
                    }
                )
        else:
            sglang_inputs = []
            for i in range(batch_size):
                sglang_inputs.append({
                    "prompt_token_ids": _pre_process_inputs(self.pad_token_id, idx[i])
                })

        # Extract token IDs and image data for SGLang Engine
        idx_list = []
        image_list = []
        for input_data in sglang_inputs:  # single pass
            idx_list.append(input_data["prompt_token_ids"])
            image_list.append(input_data.get("image_data", None))

        do_sample = prompts.meta_info.get('do_sample', True)
        validate = prompts.meta_info.get('validate', False)

        if validate:
            eval_args = prompts.meta_info.get('eval_args', {})
            kwargs = {
                'top_p': eval_args.get('top_p', self.config.validate.top_p),
                'top_k': eval_args.get('top_k', self.config.validate.top_k),
                'min_p': eval_args.get('min_p', self.config.validate.min_p),
                'temperature': eval_args.get('temperature', self.config.validate.temperature),
                'repetition_penalty': eval_args.get('repetition_penalty', self.config.validate.repetition_penalty),
                'presence_penalty': eval_args.get('presence_penalty', self.config.validate.presence_penalty),
                'n': 1,  # we should have duplicated the test data when preparing the data, instead of setting n>1 here
            }
        else:
            kwargs = {
                'top_p': self.config.top_p,
                'top_k': self.config.top_k,
                'min_p': self.config.min_p,
                'temperature': self.config.temperature,
                'repetition_penalty': self.config.repetition_penalty,
                'presence_penalty': self.config.presence_penalty,
                'n': 1,
            }
            if not do_sample:
                kwargs['best_of'] = 1
                kwargs['n'] = 1     # if greedy, only 1 response
            # training-time sampling: do_sample is True

        # nccl offload before generate
        if os.getenv("VERL_ACCL_OFFLOAD", "0") == "1":
            torch.distributed.barrier()
            log_gpu_memory_usage('before nccl offload', logger=logger, level=logging.WARN, rank=None)
            offload_nccl_communicator()
            log_gpu_memory_usage('after nccl offload', logger=logger, level=logging.WARN, rank=None)

        if self._tp_rank == 0:
            # users can customize different sampling_params at different run
            if self.config.get("enable_return_routed_experts", False) and not validate:
                expert_kwargs = {
                    "return_routed_experts": True,
                }
            else:
                expert_kwargs = {}

            with self.update_sampling_params(**kwargs):
                print(f"{self.sampling_params=}")
                output = self.inference_engine.generate(
                    prompt=None,  # because we have already convert it to prompt token id
                    sampling_params=self.sampling_params,
                    return_logprob=True,
                    input_ids=idx_list,
                    image_data=image_list,
                    use_multimodal_tito=True,
                    **expert_kwargs,
                )
        else:
            output = None
        
        # nccl onload after generate
        if os.getenv("VERL_ACCL_OFFLOAD", "0") == "1":
            log_gpu_memory_usage('before nccl load', logger=logger, level=logging.WARN, rank=None)
            load_nccl_communicator()
            log_gpu_memory_usage('after nccl load', logger=logger, level=logging.WARN, rank=None)
            torch.distributed.barrier()

        dist.barrier(self._device_mesh_cpu.get_group("tp"))
        [output] = broadcast_pyobj(
            data=[output],
            rank=self._device_mesh_cpu["tp"].get_rank(),
            dist_group=self._device_mesh_cpu["tp"].get_group(),
            src=self._device_mesh_cpu["tp"].mesh[0].item(),
            force_cpu_device=False,
        )

        for i in range(batch_size):
            train_prompt = _pre_process_inputs(self.pad_token_id, idx[i])
            train_prompt_length = len(train_prompt)
            rollout_prompt_length = output[i]["meta_info"]["prompt_tokens"]
            if train_prompt_length != rollout_prompt_length:
                print("train_prompt_text:", self.tokenizer.decode(train_prompt, skip_special_tokens=False), flush=True)
            assert train_prompt_length == rollout_prompt_length, f"prompt_tokens length mismatch, {train_prompt_length=} != {rollout_prompt_length=}"

        out = _post_process_outputs(self.tokenizer, output, self.config, non_tensor_batch['traj_uid'], global_step, validate, self._tp_rank, self.model_hf_config)

        if self.config.enable_eagle or self.config.enable_mtp:
            # count the accept length for SPS
            accept_len = [ret["meta_info"]["completion_tokens"] / (ret["meta_info"]["spec_verify_ct"] + 1e-5) for ret in output]
        else:
            accept_len = [1.0 for _ in range(len(output))]
        non_tensor_batch["sps/accept_len"] = to_numpy_object_array(accept_len)

        if self.config.enable_mtp:
            has_spec_acc_pos_wise = output[0].get("meta_info", {}).get("spec_acc_pos_wise") if output else None
            if has_spec_acc_pos_wise:
                non_tensor_batch["mtp/position_wise_acc"] = to_numpy_object_array([ret["meta_info"]["spec_acc_pos_wise"] for ret in output])

        response = out[0].to(idx.device)
        if self.config.get('logprobs', 0) > 0:
            log_probs = out[1].to(idx.device)

        if response.shape[1] < self.config.response_length:
            response = pad_sequence_to_length(response, self.config.response_length, self.pad_token_id)
            if self.config.get('logprobs', 0) > 0:
                log_probs = pad_sequence_to_length(log_probs, self.config.response_length, 0)

        seq = torch.cat([idx, response], dim=-1)

        response_length = response.size(1)
        # [bsz, 3, response_length] 16k
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.unsqueeze(0).repeat(batch_size, 1)
        # [bsz, 3, input_len] 4096
        if position_ids.dim() == 3:  # qwen2vl mrope
            delta_position_id = delta_position_id.view(batch_size, 1, -1).expand(batch_size, 3, -1)
        # TODO(sgm): fix position_ids on right_pad
        # prompt: left pad + response: right pad
        # attention_mask: [0,0,0,0,1,1,1,1, | 1,1,1,0,0,0,0,0]
        # position_ids:   [0,0,0,0,0,1,2,3, | 4,5,6,7,8,9,10,11]
        
        response_position_ids = position_ids[..., -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)
        response_attention_mask = get_response_mask(response_id=response, eos_token=eos_token_id, dtype=attention_mask.dtype)
        attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)

        # all the tp ranks should contain the same data here. data in all ranks are valid
        batch = TensorDict(
            {
                "prompts": idx,
                "responses": response,
                "input_ids": seq,  # here input_ids become the whole sentences
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            },
            batch_size=batch_size,
        )

        if self.config.get('logprobs', 0) > 0:
            batch['rollout_log_probs'] = log_probs

        meta_info = {}
        if self.config.get("enable_return_routed_experts", False):
            meta_info["replay_rollout_experts"] = True

        # free cache engine
        if self.config.free_cache_engine and self._tp_rank == 0:
            self.inference_engine.flush_cache()

        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch, meta_info=meta_info)

    @torch.no_grad()
    def generate_sequence_chunks(self, prompts: DataProto, **kwargs) -> DataProto:
        idx = prompts.batch["input_ids"]  # (bs, prompt_length)

        # used to construct attention_mask
        eos_token_id = prompts.meta_info["eos_token_id"]
        batch_size = idx.size(0)

        # Extract non-tensor data
        non_tensor_batch = prompts.non_tensor_batch
        idx_list = [idx if isinstance(idx, list) else idx.tolist() for idx in non_tensor_batch['prefill_ids']]

        if batch_size != len(non_tensor_batch['prefill_ids']):
            raise RuntimeError('sglang sharding manager is not work properly.')

        do_sample = prompts.meta_info.get('do_sample', True)
        validate = prompts.meta_info.get('validate', False)
        assert validate == False, "Chunked generation does not support validation."

        kwargs = {
            'top_p': self.config.top_p,
            'top_k': self.config.top_k,
            'min_p': self.config.min_p,
            'temperature': self.config.temperature,
            'repetition_penalty': self.config.repetition_penalty,
            'presence_penalty': self.config.presence_penalty,
            'n': 1,
        }
        if not do_sample:
            kwargs['best_of'] = 1
            kwargs['n'] = 1     # if greedy, only 1 response
        # training-time sampling: do_sample is True

        # nccl offload before generate
        if os.getenv("VERL_ACCL_OFFLOAD", "0") == "1":
            torch.distributed.barrier()
            log_gpu_memory_usage('before nccl offload', logger=logger, level=logging.WARN, rank=None)
            offload_nccl_communicator()
            log_gpu_memory_usage('after nccl offload', logger=logger, level=logging.WARN, rank=None)

        max_chunk_size = prompts.meta_info['chunk_size']
        if self._tp_rank == 0:
            import time
            ts1 = time.time()
            sorted_indices = np.argsort(-non_tensor_batch['max_tokens'])
            # users can customize different sampling_params at different run
            with self.update_sampling_params(**kwargs):
                sampling_params_list = []
                for i in range(batch_size):
                    sampling_params_list.append(copy.deepcopy(self.sampling_params))
                    sampling_params_list[-1]["max_new_tokens"] = non_tensor_batch['max_tokens'][i]
                sorted_idx_list = [idx_list[i] for i in sorted_indices]
                sorted_sampling_params_list = [sampling_params_list[i] for i in sorted_indices]
                output = self.inference_engine.generate(
                    prompt=None,  # because we have already convert it to prompt token id
                    sampling_params=sorted_sampling_params_list,
                    return_logprob=True,
                    input_ids=sorted_idx_list,
                )
                reverse_indices = np.argsort(sorted_indices)
                output = [output[i] for i in reverse_indices]
        else:
            output = None
        
        # nccl onload after generate
        if os.getenv("VERL_ACCL_OFFLOAD", "0") == "1":
            log_gpu_memory_usage('before nccl load', logger=logger, level=logging.WARN, rank=None)
            load_nccl_communicator()
            log_gpu_memory_usage('after nccl load', logger=logger, level=logging.WARN, rank=None)
            torch.distributed.barrier()
            
        dist.barrier()
        [output] = broadcast_pyobj(
            data=[output],
            rank=self._device_mesh_cpu["tp"].get_rank(),
            dist_group=self._device_mesh_cpu["tp"].get_group(),
            src=self._device_mesh_cpu["tp"].mesh[0].item(),
            # force_cpu_device=False,
        )

        for i, res in enumerate(output):
            output_token_ids, log_probs = [], []
            for log_prob, token_ids, _ in res["meta_info"]["output_token_logprobs"]:
                log_probs.append(log_prob)
                output_token_ids.append(token_ids)
            non_tensor_batch["chunk_num"][i] += 1
            # concat full response and logprobs
            if non_tensor_batch["responses"][i] is None:
                non_tensor_batch["responses"][i] = np.array(output_token_ids)
            else:
                non_tensor_batch["responses"][i] = np.concatenate([non_tensor_batch["responses"][i], output_token_ids])
            if log_probs != []:
                if non_tensor_batch["logprobs"][i] is None:
                    non_tensor_batch["logprobs"][i] = np.array(log_probs)
                else:
                    non_tensor_batch["logprobs"][i] = np.concatenate([non_tensor_batch["logprobs"][i], log_probs])

            # concat prompt and response of non-finished samples
            non_tensor_batch['prefill_ids'][i] = \
                np.concatenate((non_tensor_batch['prefill_ids'][i], output_token_ids))
            if len(non_tensor_batch["responses"][i]) >= self.config.response_length:
                non_tensor_batch["finished"][i] = True
            if not non_tensor_batch["finished"][i]:
                if not isinstance(eos_token_id, list):
                    eos_token_id = [eos_token_id]
                for token in eos_token_id:
                    if token in output_token_ids:
                        non_tensor_batch["finished"][i] = True
                        break

        # all the tp ranks should contain the same data here. data in all ranks are valid
        batch = TensorDict(
            {
                'input_ids': idx, # TODO: not return full sequence
            },
            batch_size=batch_size)
        # free cache engine
        if self.config.free_cache_engine and self._tp_rank == 0:
            self.inference_engine.flush_cache()
        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch, meta_info=prompts.meta_info)

    @torch.no_grad()
    def generate_sequences_async(self, prompts: DataProto, **kwargs) -> DataProto:
        sorted_indices = np.lexsort((prompts.non_tensor_batch['uid'], prompts.non_tensor_batch['batch_id']))
        prompts.reorder(torch.from_numpy(sorted_indices))
        idx = prompts.batch["input_ids"]  # (bs, prompt_length)
        batch_size = idx.size(0)

        do_sample = prompts.meta_info.get('do_sample', True)
        validate = prompts.meta_info.get('validate', False)
        assert validate == False, "Chunked generation does not support validation."

        kwargs = {
            'top_p': self.config.top_p,
            'top_k': self.config.top_k,
            'min_p': self.config.min_p,
            'temperature': self.config.temperature,
            'repetition_penalty': self.config.repetition_penalty,
            'presence_penalty': self.config.presence_penalty,
            'n': 1,
        }
        if not do_sample:
            kwargs['best_of'] = 1
            kwargs['n'] = 1     # if greedy, only 1 response
        # training-time sampling: do_sample is True

        async def _async_generate():
            prompt_items = prompts.chunk(batch_size)
            # Extract non-tensor data
            non_tensor_batch = prompts.non_tensor_batch
            idx_list = [idx if isinstance(idx, list) else idx.tolist() for idx in non_tensor_batch['prefill_ids']]
            if batch_size != len(non_tensor_batch['prefill_ids']):
                raise RuntimeError('sglang sharding manager is not work properly.')

            eos_token_id = prompts.meta_info['eos_token_id']
            # users can customize different sampling_params at different run
            sampling_params_list = []
            with self.update_sampling_params(**kwargs):
                print(f"{self.sampling_params=}")
                for i in range(batch_size):
                    sampling_params_list.append(copy.deepcopy(self.sampling_params))
                    sampling_params_list[-1]["max_new_tokens"] = non_tensor_batch['max_tokens'][i]

            async def async_generate_task(index):
                if self._tp_rank == 0:
                    output = await self.inference_engine.async_generate(
                        prompt=None,  # because we have already convert it to prompt token id
                        sampling_params=sampling_params_list[index],
                        return_logprob=True,
                        input_ids=idx_list[index],
                    )
                else:
                    output = None
                return index, output

            # generate async generate tasks
            async_tasks = []
            last_version = None
            for index in range(batch_size):
                # http request do not guarantee the order of requests
                if last_version is not None and last_version != non_tensor_batch['batch_id'][index]:
                    await asyncio.sleep(1)
                last_version = non_tensor_batch['batch_id'][index]
                task = asyncio.create_task(async_generate_task(index))
                async_tasks.append(task)

            generated_tokens = 0
            for completed_task in asyncio.as_completed(async_tasks):
                index, output = await completed_task
                if output is None:
                    yield DataProto()
                    continue

                non_tensor_batch = prompt_items[index].non_tensor_batch
                output_token_ids, log_probs = [], []
                if "output_token_logprobs" in output["meta_info"]:
                    for log_prob, token_ids, _ in output["meta_info"]["output_token_logprobs"]:
                        log_probs.append(log_prob)
                        output_token_ids.append(token_ids)
                non_tensor_batch["chunk_num"][0] += 1
                # concat full response and logprobs
                if non_tensor_batch["responses"][0] is None:
                    non_tensor_batch["responses"][0] = np.array(output_token_ids)
                else:
                    non_tensor_batch["responses"][0] = np.concatenate([non_tensor_batch["responses"][0], output_token_ids])
                if log_probs != []:
                    if non_tensor_batch["logprobs"][0] is None:
                        non_tensor_batch["logprobs"][0] = np.array(log_probs)
                    else:
                        non_tensor_batch["logprobs"][0] = np.concatenate([non_tensor_batch["logprobs"][0], log_probs])

                # concat prompt and response of non-finished samples
                non_tensor_batch['prefill_ids'][0] = \
                    np.concatenate((non_tensor_batch['prefill_ids'][0], output_token_ids))
                if len(non_tensor_batch["responses"][0]) >= self.config.response_length:
                    non_tensor_batch["finished"][0] = True
                if not non_tensor_batch["finished"][0]:
                    if not isinstance(eos_token_id, list):
                        eos_token_id = [eos_token_id]
                    for token in eos_token_id:
                        if token in output_token_ids:
                            non_tensor_batch["finished"][0] = True
                            break

                # all the tp ranks should contain the same data here. data in all ranks are valid
                batch = TensorDict(
                    {
                        'input_ids': prompt_items[index].batch['input_ids']
                    },
                    batch_size=1)
                yield DataProto(batch=batch, non_tensor_batch=non_tensor_batch, meta_info=prompts.meta_info)
                if len(output_token_ids) > generated_tokens:
                    generated_tokens = len(output_token_ids)
            if self._tp_rank == 0:
                print(f"TONGYI:=== Max Generated Tokens: {generated_tokens}")

        # Create new event loop for this generator
        for generated_seq in run_async_generator(_async_generate):
            yield generated_seq
        # free cache engine
        if self.config.free_cache_engine and self._tp_rank == 0:
            self.inference_engine.flush_cache()

    def get_server_url(self):
        if self.inference_engine is not None:
            return self.inference_engine.base_url
        else:
            return None
