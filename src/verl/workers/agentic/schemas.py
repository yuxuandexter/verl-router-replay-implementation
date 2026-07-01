import asyncio
import copy
import torch
import numpy as np

from pydantic import BaseModel, model_validator, ConfigDict
from typing import Any, Dict, List, Optional
from transformers import PreTrainedTokenizer, ProcessorMixin

from verl.utils.model import compute_position_id_with_mask
from verl.utils.torch_functional import pad_and_truncation_1d
from verl.utils.dataset.qwen_vl_utils import process_vision_info, process_vision_info_async
from verl.models.transformers.qwen3_vl import get_rope_index
from verl.utils.rrr_utils import pad_rollout_returned_experts_centered


BASE_CHAT_HISTORY = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "I am a user."}]


class ChatAssistantRequest(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    request_id: str

    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None
    prompt_with_chat_template: str
    response: str = ''
    # If True, skip checking the role of the last message before adding a new message.
    ignore_message_role_check: bool = False

    input_ids: List[int] | torch.Tensor
    prompt_ids: List[int] | torch.Tensor
    response_ids: List[int] | torch.Tensor = []
    position_ids: List[int] | torch.Tensor = []
    attention_mask: List[int] | torch.Tensor
    prompt_attention_mask: List[int] | torch.Tensor
    response_attention_mask: List[int] | torch.Tensor = []
    response_mask: List[int] | torch.Tensor = []
    response_logprobs: List[int] | torch.Tensor = []

    pixel_values: List[List[int]] | torch.Tensor = []
    image_grid_thw: List[int] | torch.Tensor = []
    multi_modal_inputs: Optional[Dict[str, Any]] = None

    reward_score: Optional[float] = None

    max_prompt_len: int = 4096
    max_response_len: int = 32768

    base_conv_wo_gen_prompt_end_pos: int
    base_conv_with_gen_prompt_end_pos: int

    routed_experts: torch.Tensor = None

    @model_validator(mode="before")
    @classmethod
    def initialize_request(cls, values):
        if not (messages := values.get("messages")):
            raise ValueError("messages is required for ChatAssistantRequest initialization")
        if not (tokenizer := values.pop("tokenizer", None)):
            raise ValueError("tokenizer is required for ChatAssistantRequest initialization")

        messages = copy.deepcopy(messages)
        values["messages"] = messages

        processor = values.pop("processor", None)

        if processor is not None:
            prompt_with_chat_template = processor.apply_chat_template(messages, tools=values.get("tools", None), tokenize=False, add_generation_prompt=True)
            values["prompt_with_chat_template"] = prompt_with_chat_template

            max_retry = 5
            for i in range(max_retry):
                try:
                    images, videos, video_kwargs = process_vision_info(messages, return_video_kwargs=True,
                                                                       image_patch_size=processor.image_processor.patch_size)
                    processor_output = processor(text=[prompt_with_chat_template], images=images, videos=videos, add_special_tokens=False)

                    values["input_ids"] = processor_output["input_ids"][0]
                    values["attention_mask"] = [1] * len(values["input_ids"])
                    values["pixel_values"] = processor_output.get('pixel_values', [])
                    values["image_grid_thw"] = processor_output.get('image_grid_thw', [])
                    break
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"{e}, retry to fetch image/video {i}/{max_retry}, messages: {messages}")
        else:
            prompt_with_chat_template = tokenizer.apply_chat_template(messages, tools=values.get("tools", None), tokenize=False, add_generation_prompt=True)
            values["prompt_with_chat_template"] = prompt_with_chat_template

            values["input_ids"] = tokenizer.encode(prompt_with_chat_template, add_special_tokens=False)
            values["attention_mask"] = [1] * len(values["input_ids"])

        values["prompt_ids"] = copy.deepcopy(values["input_ids"])
        values["prompt_attention_mask"] = copy.deepcopy(values["attention_mask"])

        values["base_conv_wo_gen_prompt_end_pos"] = len(tokenizer.apply_chat_template(BASE_CHAT_HISTORY, tools=values.get("tools", None), add_generation_prompt=False, tokenize=False))
        base_conv_with_gen_prompt = tokenizer.apply_chat_template(BASE_CHAT_HISTORY, tools=values.get("tools", None), add_generation_prompt=True, tokenize=False)
        if base_conv_with_gen_prompt.endswith("<think>\n"):
            base_conv_with_gen_prompt = base_conv_with_gen_prompt[:-8]
        elif base_conv_with_gen_prompt.endswith("<think>\n\n</think>\n\n"):
            base_conv_with_gen_prompt = base_conv_with_gen_prompt[:-19]
        values["base_conv_with_gen_prompt_end_pos"] = len(base_conv_with_gen_prompt)

        return values

    def __getitem__(self, key):
        return getattr(self, key)

    def _update_input_ids(self, new_input_ids: List[int], attention_mask: bool, loss_mask: bool, logprobs=None) -> None:
        """
        Update the input_ids, response_ids, response_attention_mask, and response_mask of the request in additive manner.
        """
        self.input_ids += new_input_ids
        self.response_ids += new_input_ids
        self.response_attention_mask += [int(attention_mask)] * len(new_input_ids)
        self.response_mask += [int(loss_mask)] * len(new_input_ids)
        if logprobs is None:
            self.response_logprobs += [0] * len(new_input_ids)
        else:
            assert len(logprobs) == len(new_input_ids)
            self.response_logprobs += logprobs

    def add_user_message(
        self,
        tokenizer: PreTrainedTokenizer,
        content: str,
        add_generation_prompt=True,
    ) -> None:
        # If role checking is not ignored, ensure the last message is from system or assistant before adding a user message.
        if not self.ignore_message_role_check:
            assert self.messages[-1]["role"] in ["system", "assistant"], (
                f'got role is {[x["role"] for x in self.messages]}, requires: "system", "assistant"'
            )
        self.messages.append({"role": "user", "content": content})
        content = tokenizer.apply_chat_template(
            [*BASE_CHAT_HISTORY, self.messages[-1]],
            tools=self.tools,
            # Only add generation prompt if configured to do so before assistant messages.
            add_generation_prompt=add_generation_prompt,
            tokenize=False
        )
        content = content[self.base_conv_wo_gen_prompt_end_pos:]
        content_ids = tokenizer.encode(content, add_special_tokens=False)
        self.response += content
        self._update_input_ids(content_ids, attention_mask=True, loss_mask=False)

    def add_tool_message(
        self,
        tokenizer: PreTrainedTokenizer,
        content: str,
        add_generation_prompt=True,
    ) -> None:
        if not self.ignore_message_role_check:
            assert self.messages[-1]["role"] in ["assistant"]
        self.messages.append({"role": "tool", "content": content})
        content = tokenizer.apply_chat_template([*BASE_CHAT_HISTORY, self.messages[-1]], tools=self.tools, add_generation_prompt=add_generation_prompt, tokenize=False)
        content = content[self.base_conv_wo_gen_prompt_end_pos:]
        content_ids = tokenizer.encode(content, add_special_tokens=False)
        self.response += content
        self._update_input_ids(content_ids, attention_mask=True, loss_mask=False)

    def add_assistant_message(
        self,
        tokenizer: PreTrainedTokenizer,
        content: str,
        content_ids: Optional[List[int]] = None, # we recommand to pass origin token ids from inference engine/server
        logprobs: Optional[List[float]] = None,
        tool_calls=None,
        loss_mask: bool = True, # maybe only compute last message loss
    ) -> None:
        assert self.messages[-1]["role"] in ["user", "tool"]
        # NOTE: For reasoning model, the expected 'content' here is the original, unparsed reasoning content string.
        self.messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
        content = tokenizer.apply_chat_template([*BASE_CHAT_HISTORY, self.messages[-1]], tools=self.tools, add_generation_prompt=False, tokenize=False)
        content = content[self.base_conv_with_gen_prompt_end_pos:]
        if content_ids is None:
            content_ids = tokenizer.encode(content, add_special_tokens=False)
        self.response += content
        self._update_input_ids(content_ids, attention_mask=True, loss_mask=loss_mask, logprobs=logprobs)

    def finalize(self, tokenizer, processor: Optional[ProcessorMixin] = None, routed_experts=None):
        prompt_ids = torch.tensor(self.prompt_ids, dtype=torch.long)
        prompt_attention_mask = torch.tensor(self.prompt_attention_mask, dtype=torch.long)
        
        response_ids = torch.tensor(self.response_ids, dtype=torch.long)
        response_attention_mask = torch.tensor(self.response_attention_mask, dtype=torch.long)
        response_mask = torch.tensor(self.response_mask, dtype=torch.long)
        response_logprobs = torch.tensor(self.response_logprobs, dtype=torch.float32)
        
        pad_token_id = tokenizer.pad_token_id

        self.prompt_ids = pad_and_truncation_1d(prompt_ids, max_length=self.max_prompt_len, pad_token_id=pad_token_id, left_pad=True)
        self.prompt_attention_mask = pad_and_truncation_1d(prompt_attention_mask, max_length=self.max_prompt_len, pad_token_id=0, left_pad=True)

        self.response_ids = pad_and_truncation_1d(response_ids, max_length=self.max_response_len, pad_token_id=pad_token_id, left_pad=False, truncation="right")
        self.response_attention_mask = pad_and_truncation_1d(response_attention_mask, max_length=self.max_response_len, pad_token_id=0, left_pad=False, truncation="right")
        self.response_mask = pad_and_truncation_1d(response_mask, max_length=self.max_response_len, pad_token_id=0, left_pad=False, truncation="right")
        self.response_logprobs = pad_and_truncation_1d(response_logprobs, max_length=self.max_response_len, pad_token_id=0, left_pad=False, truncation="right")

        self.input_ids = torch.cat([self.prompt_ids, self.response_ids])
        self.attention_mask = torch.cat([self.prompt_attention_mask, self.response_attention_mask])

        if processor is not None:
            self.position_ids = get_rope_index(
                processor,
                input_ids=self.input_ids,
                image_grid_thw=self.image_grid_thw,
                attention_mask=self.attention_mask,
            )
            self.multi_modal_inputs = {
                'images': self.pixel_values,
                'grid_ts': self.image_grid_thw[:, 0] if len(self.image_grid_thw) > 0 else [],
                'grid_hs': self.image_grid_thw[:, 1] if len(self.image_grid_thw) > 0 else [],
                'grid_ws': self.image_grid_thw[:, 2] if len(self.image_grid_thw) > 0 else [],
            }
        else:
            self.position_ids = compute_position_id_with_mask(self.attention_mask)

        # padding routed experts
        if routed_experts is None:
            self.routed_experts = None
        else:
            routed_experts = torch.from_numpy(routed_experts)
            self.routed_experts = pad_rollout_returned_experts_centered(routed_experts, len(response_ids), self.max_prompt_len, self.max_response_len)


async def create_chat_assistant_request_async(
    request_id: str,
    messages: List[Dict[str, Any]],
    max_prompt_len: int,
    max_response_len: int,
    tokenizer: PreTrainedTokenizer,
    processor: Optional[ProcessorMixin] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
) -> "ChatAssistantRequest":
    messages = copy.deepcopy(messages)

    values = {
        "request_id": request_id,
        "messages": messages,
        "max_prompt_len": max_prompt_len,
        "max_response_len": max_response_len,
        "tools": tools,
    }

    if processor is not None:
        prompt_with_chat_template = processor.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True
        )
        values["prompt_with_chat_template"] = prompt_with_chat_template
        max_retry = 5
        last_exception = None
        for i in range(max_retry):
            try:
                images, videos, video_kwargs = await process_vision_info_async(
                    messages,
                    return_video_kwargs=True,
                    image_patch_size=processor.image_processor.patch_size
                )

                def run_processor():
                    return processor(
                        text=[prompt_with_chat_template],
                        images=images,
                        videos=videos,
                        add_special_tokens=False
                    )

                processor_output = await asyncio.to_thread(run_processor)

                values["input_ids"] = processor_output["input_ids"][0]
                values["attention_mask"] = [1] * len(values["input_ids"])
                values["pixel_values"] = processor_output.get('pixel_values', [])
                values["image_grid_thw"] = processor_output.get('image_grid_thw', [])
                break
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"{e}, retry to fetch image/video {i}/{max_retry}, messages: {messages}")
                last_exception = e
        else:
            raise last_exception or RuntimeError(f"Failed to process vision info after {max_retry} retries")
    else:
        prompt_with_chat_template = tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True
        )
        values["prompt_with_chat_template"] = prompt_with_chat_template
        values["input_ids"] = tokenizer.encode(prompt_with_chat_template, add_special_tokens=False)
        values["attention_mask"] = [1] * len(values["input_ids"])

    values["prompt_ids"] = copy.deepcopy(values["input_ids"])
    values["prompt_attention_mask"] = copy.deepcopy(values["attention_mask"])

    values["base_conv_wo_gen_prompt_end_pos"] = len(
        tokenizer.apply_chat_template(BASE_CHAT_HISTORY, tools=tools, add_generation_prompt=False, tokenize=False)
    )
    base_conv_with_gen_prompt = tokenizer.apply_chat_template(
        BASE_CHAT_HISTORY, tools=tools, add_generation_prompt=True, tokenize=False
    )
    if base_conv_with_gen_prompt.endswith("<think>\n"):
        base_conv_with_gen_prompt = base_conv_with_gen_prompt[:-8]
    elif base_conv_with_gen_prompt.endswith("<think>\n\n</think>\n\n"):
        base_conv_with_gen_prompt = base_conv_with_gen_prompt[:-19]
    values["base_conv_with_gen_prompt_end_pos"] = len(base_conv_with_gen_prompt)

    return ChatAssistantRequest.model_construct(**values)
