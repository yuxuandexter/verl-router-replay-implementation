import os
import ray
import torch
import logging
import numpy as np
from typing import List, Dict, Any, Callable

from tensordict import TensorDict

from verl.protocol import DataProtoItem
from verl.utils.rrr_utils import pad_rollout_returned_experts_aligned
from verl.utils.torch_functional import pad_and_truncation_1d
from verl.workers.agentic.tito.utils import get_standalone_unified_message_hash, get_unified_chat_messages
from verl.workers.agentic.tito.tito_manager import TokenInTokenOutManager
from verl.workers.agentic.tito.schema import MessageItem

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv('VERL_PPO_LOGGING_LEVEL', 'WARN'))


class Slice:
    def __init__(
        self,
        new_line_token_id: int,
        hash_func: Callable,
        msg_item_dict: Dict[str, MessageItem] = {},
        max_context_len: int = 32768,
        enable_routed_experts: bool = False,
        hf_config = None,
    ):
        self.new_line_token_id = new_line_token_id
        self.hash_func = hash_func
        self.msg_item_dict = msg_item_dict
        self.max_context_len = max_context_len
        self.enable_routed_experts = enable_routed_experts
        self.hf_config = hf_config
        # prompt (first request)
        self.prompt_ids: List[int] | torch.Tensor = []
        # response (subsequent response + request)
        self.response_ids: List[int] | torch.Tensor = []
        self.response_mask: List[int] | torch.Tensor = []
        self.response_attn_mask: List[int] | torch.Tensor = []
        self.response_logprobs: List[float] | torch.Tensor = []
    
    def _update_response_ids(self, token_ids: List[int], logprobs: List[float], attn_mask: bool, loss_mask: bool):
        self.response_ids += token_ids
        self.response_attn_mask += [int(attn_mask)] * len(token_ids)
        self.response_mask += [int(loss_mask)] * len(token_ids)
        if logprobs is None:
            self.response_logprobs += [0] * len(token_ids)
        else:
            assert len(logprobs) == len(token_ids), f"logprobs({len(logprobs)}) != token_ids({len(token_ids)})"
            self.response_logprobs += logprobs
    
    def build_data_proto_item(self, slice_id, prompt_item):
        multi_modal_inputs = {
            'images': self.pixel_values,
            'grid_ts': self.image_grid_thw[:, 0] if len(self.image_grid_thw) > 0 else [], 
            'grid_hs': self.image_grid_thw[:, 1] if len(self.image_grid_thw) > 0 else [],
            'grid_ws': self.image_grid_thw[:, 2] if len(self.image_grid_thw) > 0 else [],
        }
        non_tensor_batch = {}
        non_tensor_batch.update(prompt_item.non_tensor_batch)
        non_tensor_batch.update({
            "multi_modal_inputs": ray.put(multi_modal_inputs)
        })
        non_tensor_batch.update({
            "slice_id": slice_id
        })

        meta_info = {}
        if self.routed_experts is not None:
            meta_info.update({"routed_experts": self.routed_experts})

        batch = TensorDict.from_dict({
            "prompts": self.prompt_ids,
            "responses": self.response_ids,
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "position_ids": self.position_ids,
            "response_mask": self.response_mask,
            "rollout_log_probs": self.response_logprobs,
            "score": torch.Tensor([self.reward_score]).to(self.prompt_ids.device)
        })

        return DataProtoItem(batch=batch, non_tensor_batch=non_tensor_batch, meta_info=meta_info)
    
    def finalize(self, chat_msgs, collapsed_length, score, tokenizer, processor, slice_id, prompt_item):
        if len(chat_msgs) == 0:
            prompt_msg_len = 0
        else:
            prompt_msg_len = next(
                (
                    i for i, msg in enumerate(chat_msgs) 
                    if i >= collapsed_length and msg["role"] == "assistant"
                ), 
                len(chat_msgs)
            )

        pixel_values = []
        image_grid_thw = []
        # prompts
        for idx, chat_msg in enumerate(chat_msgs[:prompt_msg_len]):
            hash_val = self.hash_func(idx, chat_msgs[idx])
            msg_item = self.msg_item_dict[hash_val]
            _token_ids = msg_item.token_ids
            if chat_msg["role"] == "user" or chat_msg["role"] == "tool":
                if chat_msgs[idx - 1]["role"] == "assistant":
                    _token_ids = [self.new_line_token_id] + msg_item.token_ids
            self.prompt_ids += _token_ids
            if msg_item.processor_output is not None:
                pixel_values.append(msg_item.processor_output.pixel_values)
                image_grid_thw.append(msg_item.processor_output.image_grid_thw)

        # response
        routed_experts = []
        for idx, chat_msg in enumerate(chat_msgs[prompt_msg_len:], start=prompt_msg_len):
            hash_val = self.hash_func(idx, chat_msg)
            msg_item = self.msg_item_dict[hash_val]
            if chat_msg["role"] == "user" or chat_msg["role"] == "tool":
                if chat_msgs[idx - 1]["role"] == "assistant":
                    _token_ids = [self.new_line_token_id] + msg_item.token_ids
                else:
                    _token_ids = msg_item.token_ids
                self._update_response_ids(_token_ids, None, attn_mask=True, loss_mask=False)
            elif chat_msg["role"] == "assistant":
                loss_mask = True
                if msg_item.logprobs is None:
                    logger.warning(f"Assistant logprobs is None!!!!!, loss_mask set to False")
                    loss_mask = False
                self._update_response_ids(msg_item.token_ids, msg_item.logprobs, attn_mask=True, loss_mask=loss_mask)
                if msg_item.routed_experts is not None:
                    routed_experts.append(msg_item.routed_experts)
            
            if msg_item.processor_output is not None:
                pixel_values.append(msg_item.processor_output.pixel_values)
                image_grid_thw.append(msg_item.processor_output.image_grid_thw)

        self.reward_score = score

        # finalize
        prompt_ids = torch.tensor(self.prompt_ids, dtype=torch.long)
        prompt_attn_mask = torch.ones_like(prompt_ids, dtype=torch.long)
        
        response_ids = torch.tensor(self.response_ids, dtype=torch.long)
        response_attn_mask = torch.tensor(self.response_attn_mask, dtype=torch.long)
        response_mask = torch.tensor(self.response_mask, dtype=torch.long)
        response_logprobs = torch.tensor(self.response_logprobs, dtype=torch.float32)

        pad_token_id = tokenizer.pad_token_id

        input_ids = torch.cat([prompt_ids, response_ids])
        attention_mask = torch.cat([prompt_attn_mask, response_attn_mask])
        prompt_logprobs = torch.zeros_like(prompt_ids, dtype=torch.float32)
        prompt_mask = torch.zeros_like(prompt_ids, dtype=torch.long)
        loss_mask = torch.cat([prompt_mask, response_mask])
        logprobs = torch.cat([prompt_logprobs, response_logprobs])
        if len(routed_experts) > 0:
            routed_experts = np.concatenate(routed_experts, axis=0)

        # FOR LESS PADDING ON RESPONSE IDS
        self.prompt_ids = input_ids[:1]
        self.response_ids = pad_and_truncation_1d(input_ids[1:], max_length=self.max_context_len - 1, pad_token_id=pad_token_id, left_pad=False, truncation="right")
        self.input_ids = pad_and_truncation_1d(input_ids, max_length=self.max_context_len, pad_token_id=pad_token_id, left_pad=False, truncation="right")
        self.attention_mask = pad_and_truncation_1d(attention_mask, max_length=self.max_context_len, pad_token_id=0, left_pad=False, truncation="right")
        self.response_mask = pad_and_truncation_1d(loss_mask, max_length=self.max_context_len, pad_token_id=0, left_pad=False, truncation="right")[1:]
        self.response_logprobs = pad_and_truncation_1d(logprobs, max_length=self.max_context_len, pad_token_id=0, left_pad=False, truncation="right")[1:]
        if len(pixel_values) != 0:
            self.pixel_values = torch.cat(pixel_values, dim=0)
        else:
            self.pixel_values = []
        if len(image_grid_thw) != 0:
            self.image_grid_thw = torch.cat(image_grid_thw, dim=0)
        else:
            self.image_grid_thw = []
        
        from verl.models.transformers.qwen3_vl import get_rope_index
        self.position_ids = get_rope_index(
            processor,
            input_ids=self.input_ids,
            image_grid_thw=self.image_grid_thw,
            attention_mask=self.attention_mask,
        )

        # padding routed experts
        if not self.enable_routed_experts:
            self.routed_experts = None
        else:
            if len(routed_experts) == 0:
                seq_len = len(input_ids)
                if hasattr(self.hf_config, "text_config"):
                    num_layers = self.hf_config.text_config.num_hidden_layers
                    num_experts_per_tok = self.hf_config.text_config.num_experts_per_tok
                    num_experts = self.hf_config.text_config.num_experts
                else:
                    num_layers = self.hf_config.num_hidden_layers
                    num_experts_per_tok = self.hf_config.num_experts_per_tok
                    num_experts = self.hf_config.num_experts
                shape = (seq_len - 1, num_layers, num_experts_per_tok)
                routed_experts = torch.randint(0, num_experts, shape, dtype=torch.int16)
            else:
                routed_experts = torch.from_numpy(routed_experts.astype(np.int16))
            self.routed_experts = pad_rollout_returned_experts_aligned(routed_experts, max_length=self.max_context_len, left_pad=False, truncation="right")
        

        return self.build_data_proto_item(slice_id, prompt_item)


class TokenInTokenOutManagerCUATrajSlicing(TokenInTokenOutManager):
    def __init__(
        self,
        new_line_token_id: int,
        max_prompt_len: int = 4096,
        max_response_len: int = 32768,
        max_context_len: int = 32768,
        enable_routed_experts: bool = False,
        hf_config = None,
    ):
        super().__init__(new_line_token_id, use_history=False)
        self.max_prompt_len = max_prompt_len
        self.max_response_len = max_response_len
        self.max_context_len = max_context_len
        # prompt (first request)
        self.prompt_ids: List[int] | torch.Tensor = []
        # response (subsequent response + request)
        self.response_ids: List[int] | torch.Tensor = []
        self.response_mask: List[int] | torch.Tensor = []
        self.response_attn_mask: List[int] | torch.Tensor = []
        self.response_logprobs: List[float] | torch.Tensor = []

        self.enable_routed_experts = enable_routed_experts
        self.hf_config = hf_config
    
    def hash_key(self, index, message, *args):
        if message["role"] == "user":
            ignore_index = True
        else:
            ignore_index = False
        return get_standalone_unified_message_hash(index, message, ignore_index)

    def get_generate_request_payload(self, msgs) -> Dict[str, Any]:
        input_ids, image_data, pixel_values, image_grid_thw = [], [], [], []
        chat_msgs = get_unified_chat_messages(msgs, self.tool_calls_dict)

        for idx, msg_item, _ in self._iter_recorded_messages(chat_msgs):
            if idx >= 1 and chat_msgs[idx - 1]["role"] == "assistant":
                input_ids.append(self.new_line_token_id)
            input_ids.extend(msg_item.token_ids)
            # process image(for debug)
            if msg_item.image_data:
                image_data.extend(msg_item.image_data if isinstance(msg_item.image_data, list) else [msg_item.image_data])
            # process processor output
            if msg_item.processor_output is not None:
                pixel_values.append(msg_item.processor_output.pixel_values)
                image_grid_thw.append(msg_item.processor_output.image_grid_thw)
        
        pixel_values = torch.cat(pixel_values, dim=0)
        image_grid_thw = torch.cat(image_grid_thw, dim=0)

        image_data = image_data if image_data else None
        return {
            "input_ids": input_ids,
            "image_data": image_data,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }
    
    def finalize(self, score, tokenizer, messages_list, processor, prompt_item, validate):
        data_proto_items = []

        # only keep the last message when validation
        if validate:
            messages_list = messages_list[-1:]

        for idx, msgs in enumerate(messages_list):
            # collapsed_length is for turn & collapsed msg is 1 + n * 2 (1 for system, n for user+assist)
            collapsed_length = msgs["collapsed_length"] * 2 + 1
            msgs = msgs["messages"]
            chat_msgs = get_unified_chat_messages(msgs, self.tool_calls_dict)
            slice = Slice(
                new_line_token_id=self.new_line_token_id,
                hash_func=self.hash_key,
                msg_item_dict=self.msg_item_dict,
                max_context_len=self.max_context_len,
                enable_routed_experts=self.enable_routed_experts,
                hf_config=self.hf_config,
            )
            data_proto_item = slice.finalize(chat_msgs, collapsed_length, score, tokenizer, processor, idx, prompt_item)
            data_proto_items.append(data_proto_item)
        return data_proto_items