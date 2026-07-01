import asyncio
import logging
import os
from uuid import uuid4
import numpy as np
import ray
import torch
import aiohttp
from tensordict import TensorDict

from transformers import AutoConfig

from verl.protocol import DataProtoItem
from verl.workers.agentic.base import BaseAgent, AgentRegistry
from verl.workers.agentic.schemas import ChatAssistantRequest, create_chat_assistant_request_async
from verl.utils.rrr_utils import extract_routed_experts_from_meta_info


logger = logging.getLogger(__file__)
logger.setLevel(os.getenv('VERL_PPO_LOGGING_LEVEL', 'WARN'))


async def save_mm_items(dir_path, step, uid, mm_items):
    target_dir = os.path.join(dir_path, f"step_{step}")
    file_name = f"{uid}-mm_items.pt"
    file_path = os.path.join(target_dir, file_name)
    def save_call():
        os.makedirs(target_dir, exist_ok=True)
        torch.save(mm_items, file_path)
        return file_path

    save_path = await asyncio.to_thread(save_call)
    return save_path


@AgentRegistry.register("simple_assistant")
class SimpleAssistant(BaseAgent):
    def __init__(self, config, base_url, api_key, model_name, tokenizer, processor=None):
        super().__init__(config, base_url, api_key, model_name, tokenizer, processor)
        self.rollout_config = self.config.actor_rollout_ref.rollout
        self.agent_config = self.config.agent.simple_assistant
        self.save_dir = os.path.join(self.config.trainer.default_local_dir, "processor_output")
        self.hf_config = AutoConfig.from_pretrained(config.actor_rollout_ref.model.hf_config)
        self.enable_return_routed_experts = self.config.actor_rollout_ref.rollout.get("enable_return_routed_experts", False)

    async def run_chat_completion(self, messages, sampling_params):
        sampling_params["max_tokens"] = sampling_params["max_new_tokens"]
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None),
            ) as session:
                async with session.post(
                    url=f"{self.base_url}/v1/chat/completions",
                    headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
                    json=dict(
                        model=self.model_name,
                        messages=messages,
                        **sampling_params,
                    ),
                ) as response:
                    data = await response.json()
                    response_str = data['choices'][0]['message']['content']
                    return response_str
        finally:
            await session.close()

    def _preprocess_data_into_request(self, item: DataProtoItem) -> ChatAssistantRequest:
        messages = item.non_tensor_batch["messages"]
        if isinstance(messages, np.ndarray):
            messages = messages.tolist()
        req = ChatAssistantRequest(
            request_id=str(uuid4()),
            messages=messages,
            max_prompt_len=self.config.data.max_prompt_length,
            max_response_len=self.config.data.max_response_length,
            tokenizer=self.tokenizer,
            processor=self.processor,
        )
        return req

    async def _preprocess_data_into_request_async(self, item: DataProtoItem) -> ChatAssistantRequest:
        messages = item.non_tensor_batch["messages"]
        if isinstance(messages, np.ndarray):
            messages = messages.tolist()
        req = await create_chat_assistant_request_async(
            request_id=str(uuid4()),
            messages=messages,
            max_prompt_len=self.config.data.max_prompt_length,
            max_response_len=self.config.data.max_response_length,
            tokenizer=self.tokenizer,
            processor=self.processor,
        )
        return req

    def _postprocess_response_into_data(self, request: ChatAssistantRequest, item: DataProtoItem) -> DataProtoItem:
        batch = TensorDict.from_dict({
            "prompts": request["prompt_ids"],
            "responses": request["response_ids"],
            "input_ids": request["input_ids"],  # here input_ids become the whole sentences
            "attention_mask": request["attention_mask"],
            "position_ids": request["position_ids"],
            "rollout_log_probs": request["response_logprobs"],
        })
        non_tensor_batch = item.non_tensor_batch
        if request["multi_modal_inputs"] is not None:
            non_tensor_batch["multi_modal_inputs"] = ray.put(request["multi_modal_inputs"])
        meta_info = {}
        meta_info.update(item.meta_info)
        if self.enable_return_routed_experts:
            meta_info.update({"routed_experts": request["routed_experts"]})
        return DataProtoItem(batch=batch, non_tensor_batch=non_tensor_batch, meta_info=meta_info)

    async def single_run(self, item: DataProtoItem) -> tuple[DataProtoItem, dict]:
        req = await self._preprocess_data_into_request_async(item)
        sampling_params = self.get_sampling_params(item, rollout_config=self.rollout_config, agent_config=self.agent_config)

        if req.pixel_values is not None and len(req.pixel_values) > 0:
            step = item.meta_info["global_step"]
            mm_items_file = await save_mm_items(self.save_dir, step, str(uuid4()), {
                "pixel_values": req.pixel_values,
                "image_grid_thw": req.image_grid_thw,
            })

            images = {
                "format": "processor_output",
                "file_path": mm_items_file,
            }
        else:
            images = None

        validate = item.meta_info.get("validate", False)
        if self.enable_return_routed_experts and not validate:
            routed_experts_params = {
                "return_routed_experts": self.enable_return_routed_experts,
            }
        else:
            routed_experts_params = None

        response, response_ids, response_logprobs, finish_reason, _, data = await self.run_generate(req.prompt_ids, sampling_params, image_data=images, use_multimodal_tito=True, routed_experts_params=routed_experts_params, check_content_type=False, return_origin_resp=True)
        if self.enable_return_routed_experts and not validate:
            reconstructed_array = extract_routed_experts_from_meta_info(data)
            if hasattr(self.hf_config, "text_config"):
                num_layers = self.hf_config.text_config.num_hidden_layers
                num_experts_per_tok = self.hf_config.text_config.num_experts_per_tok
            else:
                num_layers = self.hf_config.num_hidden_layers
                num_experts_per_tok = self.hf_config.num_experts_per_tok
            new_routed_experts = reconstructed_array.astype(np.int16).reshape(-1, num_layers, num_experts_per_tok)
        else:
            new_routed_experts = None
        req.add_assistant_message(self.tokenizer, response, content_ids=response_ids, tool_calls=None, logprobs=response_logprobs)
        req.finalize(self.tokenizer, processor=self.processor, routed_experts=new_routed_experts)
        new_item = self._postprocess_response_into_data(req, item)
        return new_item, {}
