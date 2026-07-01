import os
import torch
import logging
import numpy as np
from typing import List, Optional

from verl.utils.rrr_utils import pad_rollout_returned_experts_aligned
from verl.utils.model import compute_position_id_with_mask
from verl.utils.torch_functional import pad_and_truncation_1d
from verl.workers.agentic.tito.utils import get_unified_message_hash, DEFAULT_HASH, get_unified_chat_messages
from verl.workers.agentic.tito.tito_manager import TokenInTokenOutManager

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv('VERL_PPO_LOGGING_LEVEL', 'WARN'))


class TokenInTokenOutManagerSWE(TokenInTokenOutManager):
    def __init__(
        self,
        new_line_token_id: int,
        max_prompt_len: int = 4096,
        max_response_len: int = 32768,
        max_context_len: int = 32768,
        enable_routed_experts: bool = False,
        hf_config = None,
    ):
        super().__init__(new_line_token_id)
        self.max_prompt_len = max_prompt_len
        self.max_response_len = max_response_len
        self.max_context_len = max_context_len
        # prompt (first request)
        self.prompt_ids: List[int] | torch.Tensor = []
        self.prompt_logprobs: List[float] | torch.Tensor = []
        # response (subsequent response + request)
        self.response_ids: List[int] | torch.Tensor = []
        self.response_mask: List[int] | torch.Tensor = []
        self.response_attn_mask: List[int] | torch.Tensor = []
        self.response_logprobs: List[float] | torch.Tensor = []
        # finalize
        self.reward_score: Optional[float] = None
        self.input_ids: List[int] | torch.Tensor = []
        self.position_ids: List[int] | torch.Tensor = []
        self.token_level_penalties: List[float] | torch.Tensor = []
        self.last_full_routed_experts = None # for debug
        self.enable_routed_experts = enable_routed_experts
        self.hf_config = hf_config
    
    def hash_key(self, index, message, pre_hash):
        return get_unified_message_hash(index, message, pre_hash)
    
    def _update_response_ids(self, token_ids: List[int], logprobs: List[float], attn_mask: bool, loss_mask: bool, token_level_penalties: float):
        self.response_ids += token_ids
        self.response_attn_mask += [int(attn_mask)] * len(token_ids)
        self.response_mask += [int(loss_mask)] * len(token_ids)
        self.token_level_penalties += [token_level_penalties] * len(token_ids)
        if logprobs is None:
            self.response_logprobs += [0] * len(token_ids)
        else:
            assert len(logprobs) == len(token_ids), f"logprobs({len(logprobs)}) != token_ids({len(token_ids)})"
            self.response_logprobs += logprobs
    
    def format_checker(self, message, observation, key, max_tool_call_nums=0, scaffold = 'openhands'):
        if type(observation) is list:
            newobservation = ""
            for m in observation:
                newobservation += m[m["type"]]
            observation = newobservation
        result = True
        if key == "tool_call":
            if scaffold == 'openhands':
                if observation.startswith("ERROR:\n") or observation.startswith("Please continue working on the task on"):
                    result = False
            elif scaffold == 'sweagent':
                prefixs = [
                    "Your last output did not use any tool calls!",
                    "OBSERVATION:\nInvalid `view_range`",
                    "OBSERVATION:\nThe parent directory",
                    "OBSERVATION:\nThe `view_range` parameter is not allowed when `path` points to a directory.",
                    "OBSERVATION:\nFile already exists at:",
                    "OBSERVATION:\nNo replacement was performed",
                    "OBSERVATION:\nInvalid `insert_line` paramete",
                    "OBSERVATION:\nNo edit history found for",
                ]
                for prefix in prefixs:
                    if observation.startswith(prefix):
                        result = False
                        break
            elif scaffold == 'mini_sweagent':
                if observation.startswith("Please always provide EXACTLY ONE action in triple backticks"):
                    result = False
        elif key == "actually":
            if message["content"] is None:
                actually_num = 0
            elif type(message["content"]) is list:
                content = ""
                for m in message["content"]:
                    content += m[m["type"]]
                actually_num = content.lower().count("\nactually")
            else:
                actually_num = message["content"].lower().count("\nactually")
            if actually_num < 10:
                if "tool_calls" in message and message["tool_calls"] is not None:
                    for tool in message["tool_calls"]:
                        if "function" in tool and tool['function']['name'] == "thought" and "arguments" in tool['function']['arguments'] and type(tool['function']['arguments']) is str:
                            actually_num = tool['function']['arguments'].lower().count("\nactually")
            if actually_num >= 10:
                result = False
        elif key == "tool_call_nums":
            if "tool_calls" in message and message["tool_calls"] is not None:
                tool_num = len(message["tool_calls"])
                if tool_num > max_tool_call_nums:
                    result = False
        return result
    
    def bad_format_checker(self, messages, i, n_messages, token_level_bad_pattern, default_score, max_tool_call_nums=0, scaffold='openhands'):
        if token_level_bad_pattern is None or i >= len(messages):
            return default_score
        # check tool call 正确性
        message = messages[i]
        if i != n_messages - 1:
            observation = messages[i + 1]['content']
            if not self.format_checker(message, observation, "tool_call", scaffold=scaffold):
                token_scores = token_level_bad_pattern
            else:
                token_scores = default_score
        else:
            token_scores = default_score
        # check actually
        observation = None
        if token_scores != token_level_bad_pattern and not self.format_checker(message, observation, "actually"):
            token_scores = token_level_bad_pattern
        # check max tool call nums
        if token_scores != token_level_bad_pattern and max_tool_call_nums > 0 and not self.format_checker(message, observation, "tool_call_nums", max_tool_call_nums):
            token_scores = token_level_bad_pattern
        return token_scores
    
    def finalize(self, score, tokenizer, token_level_bad_pattern, messages, max_tool_call_nums=0, default_score=0, scaffold='openhands'):
        chat_msgs = get_unified_chat_messages(messages, self.tool_calls_dict)
        pre_hash = DEFAULT_HASH
        if len(chat_msgs) == 0:
            prompt_msg_len = 0
        else:
            prompt_msg_len = next(
                (i for i, msg in enumerate(chat_msgs) if msg["role"] == "assistant"), 
                len(chat_msgs)
            )
        # prompts
        for idx in range(prompt_msg_len):
            cur_hash = self.hash_key(idx, chat_msgs[idx], pre_hash)
            msg_item = self.msg_item_dict[cur_hash]
            self.prompt_ids += msg_item.token_ids
            pre_hash = cur_hash
        # response
        routed_experts = []
        for idx, chat_msg in enumerate(chat_msgs[prompt_msg_len:], start=prompt_msg_len):
            cur_hash = self.hash_key(idx, chat_msg, pre_hash)
            msg_item = self.msg_item_dict[cur_hash]
            if chat_msg["role"] == "user" or chat_msg["role"] == "tool":
                if chat_msgs[idx - 1]["role"] == "assistant":
                    _token_ids = [self.new_line_token_id] + msg_item.token_ids
                else:
                    _token_ids = msg_item.token_ids
                self._update_response_ids(_token_ids, None, attn_mask=True, loss_mask=False, token_level_penalties=default_score)
            elif chat_msg["role"] == "assistant":
                loss_mask = True
                if token_level_bad_pattern is not None:
                    token_scores = self.bad_format_checker(chat_msgs, idx, len(chat_msgs), token_level_bad_pattern, default_score, max_tool_call_nums, scaffold)
                else:
                    token_scores = default_score
                
                if msg_item.logprobs is None:
                    logger.warning(f"Assistant logprobs is None!!!!!, loss_mask set to False")
                    loss_mask = False

                self._update_response_ids(msg_item.token_ids, msg_item.logprobs, attn_mask=True, loss_mask=loss_mask, token_level_penalties=token_scores)
                if msg_item.routed_experts is not None:
                    routed_experts.append(msg_item.routed_experts)
            pre_hash = cur_hash
        self.reward_score = score

        # finalize
        prompt_ids = torch.tensor(self.prompt_ids, dtype=torch.long)
        prompt_attn_mask = torch.ones_like(prompt_ids, dtype=torch.long)
        
        response_ids = torch.tensor(self.response_ids, dtype=torch.long)
        response_attn_mask = torch.tensor(self.response_attn_mask, dtype=torch.long)
        response_mask = torch.tensor(self.response_mask, dtype=torch.long)
        response_logprobs = torch.tensor(self.response_logprobs, dtype=torch.float32)

        token_level_penalties = torch.tensor(self.token_level_penalties, dtype=torch.float32)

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
        self.position_ids = compute_position_id_with_mask(self.attention_mask)
        self.token_level_penalties = pad_and_truncation_1d(token_level_penalties[1:], max_length=self.max_context_len - 1, pad_token_id=0, left_pad=False, truncation="right")
        # padding routed experts
        if not self.enable_routed_experts:
            self.routed_experts = None
        else:
            if len(routed_experts) == 0:
                seq_len = len(input_ids)
                shape = (seq_len - 1, self.hf_config.num_hidden_layers, self.hf_config.num_experts_per_tok)
                routed_experts = torch.randint(0, self.hf_config.num_experts, shape, dtype=torch.int16)
            else:
                routed_experts = torch.from_numpy(routed_experts.astype(np.int16))
            self.routed_experts = pad_rollout_returned_experts_aligned(routed_experts, max_length=self.max_context_len, left_pad=False, truncation="right")