#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CUA Agent Chat Implementation for OSWorld Integration

This module implements a chat-based agent that interfaces with OSWorld server
for reinforcement learning training. It handles message format conversion,
task execution, and data preprocessing/postprocessing for PPO training.
"""

import logging
import os
import ray
from datetime import datetime

import asyncio
import torch
from tensordict import TensorDict
from fastapi import Request
from fastapi.responses import JSONResponse
import aiohttp
import threading

from transformers import AutoConfig

from verl.protocol import DataProtoItem
from verl.utils.rrr_utils import extract_routed_experts_from_meta_info
from verl.utils.lmm_call.oss_utils import OssHelper
from verl.workers.agentic.base import AgentRegistry
from verl.workers.agentic.cua.cua_base import CUABase
from verl.workers.agentic.cua.utils import save_mm_items, clearup_task_files_to_latest, load_mm_image
from verl.workers.agentic.openai.chat_convert import ChatCompletionConverter
from verl.workers.agentic.tito.utils import DEFAULT_HASH, dump_messages
from verl.workers.agentic.tito.tito_manager_cua import TokenInTokenOutManagerCUA
from verl.workers.agentic.cua.cua_base import DEFAULT_SYSTEM_PROMPT

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest


# Configure logger for VERL PPO training
logger = logging.getLogger(__file__)
log_level = os.getenv('VERL_PPO_LOGGING_LEVEL', 'WARNING')
logger.setLevel(getattr(logging, log_level.upper(), logging.WARNING))
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)

@AgentRegistry.register("cua_tito")
class CUAAgentTITO(CUABase):
    """
    CUA Agent for vision-language models that interfaces with OSWorld server.
    Token-In-Token-Out style.
    
    Handles multimodal chat interactions with OSWorld environment for RL training.
    Provides message format conversion, preprocessing/postprocessing for PPO training,
    and output assembly as DataProtoItem.
    """

    def __init__(self, config, base_url, api_key, model_name, tokenizer, processor=None):
        """
        Initialize CUA Agent Chat.
        
        Args:
            config: Configuration object containing agent settings
            base_url: Base URL for OSWorld server
            api_key: API key for authentication
            model_name: Name of the model to use
            tokenizer: Tokenizer for text processing
            processor: Optional processor for vision-language models
        """
        super().__init__(config, base_url, api_key, model_name, tokenizer)
        
        try:
            self.agent_config = self.config.agent.cua_tito
        except Exception:
            self.agent_config = getattr(self.config, 'agent', {})
        
        self.hf_config = AutoConfig.from_pretrained(config.actor_rollout_ref.model.hf_config)
        self.enable_return_routed_experts = self.config.actor_rollout_ref.rollout.get("enable_return_routed_experts", False)

        self.save_dir = os.path.join(self.config.trainer.default_local_dir, "processor_output")
        self.processor = processor

        assert self.processor is not None, "processor is not None"

        self.use_oss = self.agent_config.get("use_oss", True)
        if self.use_oss:
            try:
                bucket_name = os.environ["OSS_BUCKET_NAME"]
            except KeyError:
                raise EnvironmentError("Required environment variable 'OSS_BUCKET_NAME' is not set.")
            self.oss_client = OssHelper("", "", bucket_name)
        else:
            self.oss_client = None

        self.listen_port = self._find_available_port(self.agent_config.get('listen_port', 0))
        self._ignore_content_type_check = self.agent_config.get('ignore_content_type_check', False)

        self._start_proxy_server()

    async def dummy_tito_manager(self, messages, remote_task_id, validate):
        logger.warning("WARNING: fail to get tito_manager, create a dummy manager.")
        chat_request = ChatCompletionRequest(
            messages=messages,
            model="qwen"
        )
        tito_manager = TokenInTokenOutManagerCUA(
            new_line_token_id=self.tokenizer.eos_token_id,
            max_prompt_len=self.config.data.max_prompt_length,
            max_response_len=self.config.data.max_response_length,
            max_context_len=self.config.data.max_context_length,
            enable_routed_experts=self.enable_return_routed_experts and not validate,
            hf_config=self.hf_config,
        )
        chat_converter = ChatCompletionConverter(
            tokenizer=self.tokenizer, 
            is_multimodal=True,
            jinja_template_content_format="openai",
            tito_manager=tito_manager,
            remote_task_id=remote_task_id,
            agent_log_dir=self.agent_log_dir,
        )
        msg_items = chat_converter.process_subsequent_request(chat_request, 0)
        tito_manager.add_message_items(msg_items, DEFAULT_HASH)
        return tito_manager


    async def _build_output_data_proto(
        self, task_id: int, item: DataProtoItem, result: dict, state: dict, agent_task_metrics: dict
    ) -> DataProtoItem:
        tito_manager = state.get("tito_manager", None)
        messages = result.get("messages", [])
        messages_length = len(messages)
        validate = state.get("validate", False)
        remote_task_id = state.get("remote_task_id", "dummy")
        if tito_manager is None or messages_length == 0:
            logger.warning("TONGYI: NOT FOUND tito manager, state:", state)
            messages = [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": "This is an error messages and will not be used."},
            ]
            tito_manager = await self.dummy_tito_manager(messages, remote_task_id, validate)
            messages_length = len(messages)

        recorded_msg_length, _, _ = tito_manager.get_recorded_message_length(messages)
        if messages_length != recorded_msg_length:
            logger.warning(f"task_status({agent_task_metrics["agent_task/task_status"]}) messages length({messages_length}) not equal to recorded msg length({recorded_msg_length})")

        step = item.meta_info["global_step"]

        clean_task = asyncio.create_task(
            asyncio.to_thread(clearup_task_files_to_latest, self.save_dir, step, remote_task_id)
        )

        try:
            tito_manager.finalize(
                result.get("score", 0),
                self.tokenizer,
                messages,
                self.processor,
            )
        except Exception as e:
            dump_messages(tito_manager, messages, remote_task_id, "finalize_exception", self.agent_log_dir)
            raise e
        
        pixel_values = tito_manager.pixel_values
        image_grid_thw = tito_manager.image_grid_thw
        multi_modal_inputs = {
            'images': pixel_values,
            'grid_ts': image_grid_thw[:, 0] if len(image_grid_thw) > 0 else [], 
            'grid_hs': image_grid_thw[:, 1] if len(image_grid_thw) > 0 else [],
            'grid_ws': image_grid_thw[:, 2] if len(image_grid_thw) > 0 else [],
        }
        non_tensor_batch = {}
        non_tensor_batch.update(item.non_tensor_batch)
        non_tensor_batch.update({
            "multi_modal_inputs": ray.put(multi_modal_inputs)
        })

        meta_info = {}
        meta_info.update(item.meta_info)
        meta_info.update({"metrics": agent_task_metrics})
        if tito_manager.routed_experts is not None:
            meta_info.update({"routed_experts": tito_manager.routed_experts})

        batch = TensorDict.from_dict({
            "prompts": tito_manager.prompt_ids,
            "responses": tito_manager.response_ids,
            "input_ids": tito_manager.input_ids,
            "attention_mask": tito_manager.attention_mask,
            "position_ids": tito_manager.position_ids,
            "response_mask": tito_manager.response_mask,
            "rollout_log_probs": tito_manager.response_logprobs,
            "score": torch.Tensor([tito_manager.reward_score]).to(tito_manager.prompt_ids.device)
        })

        await clean_task
        return DataProtoItem(batch=batch, non_tensor_batch=non_tensor_batch, meta_info=meta_info)

    async def _process_single_msg_item(self, msg_item):
        assert msg_item.role in ["system", "user", "tool"], "Only process agent new message"
        
        if msg_item.image_data is None:
            return
        images = []
        tasks = [load_mm_image(item, self.use_oss, self.oss_client) for item in msg_item.image_data]
        image_results = await asyncio.gather(*tasks)
        images = [item for item in image_results if item is not None]
        
        def processor_call():
            text = self.tokenizer.decode(msg_item.token_ids)
            return self.processor.__call__(text=[text], images=images, return_tensors="pt")

        processor_output = await asyncio.to_thread(processor_call)
        msg_item.token_ids = processor_output.input_ids[0].tolist()
        msg_item.processor_output = processor_output

    async def process_msg_items(self, new_msg_items):
        tasks = [self._process_single_msg_item(msg_item) for msg_item in new_msg_items]
        await asyncio.gather(*tasks)

    async def _forward_chat_completion_request(self, request: Request):
        request_data = await request.json()
        task_id, try_idx = self._extract_task_id_and_try_idx_from_request(request)
        if task_id < 0:
            logger.warning(f'Failed to extract task_id from request headers: {request.headers}')
            state = None
            return JSONResponse(
                status_code=500,
                content={"error": "Failed to extract task_id from request"}
            )
        
        state = self._get_task_state(task_id)
        if state is None:
            logger.warning(f'recv an unexpected request from a finished/cancelled task({task_id=})')
            return JSONResponse(
                status_code=500,
                content={"error": f"the task({task_id=} has been already finished or cancelled"}
            )
        stop_signal = state['stop_signal']
        if stop_signal.is_set():
            logger.warning(f'recv a request from a cancelled task({task_id=})')
            return JSONResponse(
                status_code=500,
                content={"error": f"the task({task_id=} has been already cancelled"}
            )
        validate = state.get("validate", False)
        chat_request = ChatCompletionRequest.model_validate(request_data)
        tito_manager: TokenInTokenOutManagerCUA = state.get("tito_manager", None)
        chat_converter: ChatCompletionConverter = state.get("chat_converter", None)
        remote_task_id = state.get("remote_task_id", "dummy")
        if tito_manager is None:
            tito_manager = TokenInTokenOutManagerCUA(
                new_line_token_id=self.tokenizer.encode("\n")[0],
                max_prompt_len=self.config.data.max_prompt_length,
                max_response_len=self.config.data.max_response_length,
                max_context_len=self.config.data.max_context_length,
                enable_routed_experts=self.enable_return_routed_experts and not validate,
                hf_config=self.hf_config,
            )
            chat_converter = ChatCompletionConverter(
                tokenizer=self.tokenizer, 
                is_multimodal=True,
                jinja_template_content_format="openai",
                tito_manager=tito_manager,
                remote_task_id=remote_task_id,
                agent_log_dir=self.agent_log_dir,
            )
            state["chat_converter"] = chat_converter
            state["tito_manager"] = tito_manager
        pre_msg_length, pre_routed_experts_length, pre_hash = tito_manager.get_recorded_message_length(request_data['messages'])
        new_msg_items = chat_converter.process_subsequent_request(chat_request, pre_msg_length)

        await self.process_msg_items(new_msg_items)

        pre_hash = tito_manager.add_message_items(new_msg_items, pre_hash)
        generate_req_payload = tito_manager.get_generate_request_payload(request_data['messages'])
        sampling_params = state["sampling_params"]

        # create temporary mm_items file
        pixel_values = generate_req_payload["pixel_values"]
        image_grid_thw = generate_req_payload["image_grid_thw"]
        step = state["prompt"].meta_info["global_step"]
        mm_items_file = await save_mm_items(self.save_dir, step, remote_task_id, pre_msg_length // 2, {
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        })

        images = {
            "format": "processor_output",
            "file_path": mm_items_file,
        }

        if stop_signal.is_set():
            logger.warning(f'recv a request from a cancelled task({task_id=})')
            return JSONResponse(
                status_code=500,
                content={"error": f"the task({task_id=} has been already cancelled"}
            )

        if self.enable_return_routed_experts and not validate:
            routed_experts_params = {
                "return_routed_experts": self.enable_return_routed_experts,
                "pre_recorded_experts_length": pre_routed_experts_length,
            }
        else:
            routed_experts_params = None

        task = asyncio.create_task(self.run_generate(generate_req_payload["input_ids"], sampling_params, routed_experts_params=routed_experts_params, image_data=images, use_multimodal_tito=True, check_content_type=True, return_origin_resp=True))
        while not task.done():
            if stop_signal.is_set():
                task.cancel()
                logger.warning(f'recv a request from a cancelled task({task_id=})')
                return JSONResponse(
                    status_code=500,
                    content={"error": f"the task({task_id=} has been already cancelled"}
                )
            await asyncio.sleep(0.1)
        text, output_ids, output_logprobs, error_content, resp, data = await task

        if resp is None:
            error_content = error_content
            logger.warning(f"task_id={task_id} [Generation error] error content: {error_content}")
            return JSONResponse(
                status_code=500,
                content={"error": error_content}
            )
        if resp.status != 200:
            error_content = await resp.text()
            logger.warning(f"task_id={task_id} [Generation error] HTTP error {resp.status}: {error_content}")
            return JSONResponse(
                status_code=resp.status,
                content=error_content,
            )
        if await request.is_disconnected():
            logger.warning(f"task_id={state.get("task_id")} remote_task_id={state.get("remote_task_id")} Client disconnected")
            return JSONResponse({"message": "Client disconnected"})

        if stop_signal.is_set():
            logger.warning(f'recv a request from a cancelled task({task_id=})')
            return JSONResponse(
                status_code=500,
                content={"error": f"the task({task_id=} has been already cancelled"}
            )
            
        try:
            response = chat_converter.build_chat_response(chat_request, data, text)
            if self.enable_return_routed_experts and not validate:
                reconstructed_array = extract_routed_experts_from_meta_info(data)
                if hasattr(self.hf_config, "text_config"):
                    num_layers = self.hf_config.text_config.num_hidden_layers
                    num_experts_per_tok = self.hf_config.text_config.num_experts_per_tok
                else:
                    num_layers = self.hf_config.num_hidden_layers
                    num_experts_per_tok = self.hf_config.num_experts_per_tok
                new_routed_experts = reconstructed_array.reshape(-1, num_layers, num_experts_per_tok)
            else:
                new_routed_experts = None
            tito_manager.add_response_message_item(
                msg_pos=len(chat_request.messages),
                resp_msg=response.choices[0].message.model_dump(),
                resp_token_ids=output_ids,
                resp_logprobs=output_logprobs,
                pre_hash=pre_hash,
                routed_experts=new_routed_experts,
            )
            return response
        except aiohttp.ContentTypeError:
            text = await resp.text()
            logger.warning(f"task_id={task_id} [Generation error] Failed to parse response as JSON; response {text}")
            return JSONResponse(
                status_code=500,
                content={"error": "Invalid response format from upstream server"}
            )

    async def single_run(self, item: DataProtoItem) -> tuple[DataProtoItem, dict]:
        """
        Execute a single task via OSWorld server.
        
        Args:
            item: Input data item containing the task
            
        Returns:
            tuple: (DataProtoItem, dict) with training data and metrics
        """
        task_id = await self._get_next_task_id()
        validate = item.meta_info.get('validate', False)

        # Get base sampling params
        sampling_params = self.get_sampling_params(item, rollout_config=self.rollout_config, agent_config=self.agent_config)
        
        # Training mode: Handle zero_temperature_rate
        if not validate and self.agent_config.get('zero_temperature_rate', 0) > 0:
            import random
            if random.random() < self.agent_config.get('zero_temperature_rate', 0):
                sampling_params['temperature'] = 0.0
                logger.debug(f"Task {task_id}: Using temperature=0.0 for training (zero_temperature_rate)")

        router_url = self._get_router_url()
        try_idx = 0
        retries = self.agent_config.get('retry_times', 1)
        start_time = datetime.now()
        stop_signal = threading.Event()
        result = None

        # init task state
        state = {
            "task_id": task_id,
            "prompt": item,
            "sampling_params": sampling_params,
            "stop_signal": stop_signal,
        }
        self._set_task_state(task_id, state)

        while try_idx < retries:
            try_idx += 1
            try:
                if try_idx > 1:
                    await asyncio.sleep(self.agent_config.get('retry_interval', 30))
                payload = self._compose_osworld_request(task_id, item, sampling_params, try_idx)
                remote_task_id = await self._create_remote_task(router_url, payload)
                state['remote_task_id'] = remote_task_id
                logger.debug(f"[CUA Agent] Successfully create remote task {remote_task_id}")
                result = await self._poll_until_finish(router_url, remote_task_id)
                break
            except asyncio.CancelledError:
                stop_signal.set()
                self._remove_task_state(task_id)
                logger.info(f'the task {task_id=} has been cancelled because of oversampling')
                raise
            except Exception:
                logger.exception("OSWorld task execution failed, preparing to retry")
                result = None
                continue
        
        stop_signal.set()
        self._remove_task_state(task_id)

        if result is None:
            raise RuntimeError("OSWorld task execution failed")
        
        messages = result.get('messages') or []
        status = result.get('status', 'Completed')
        score = result.get('score', 0)
        detail = result.get('detail')
        result_dir = result.get('result_dir')
        step_count = result.get('step_count')

        agent_task_metrics = {
            "agent_task/task_status": status,
            "agent_task/turns_count": max(0, len(messages) - 2),
            "agent_task/retry_count": try_idx - 1,
            "agent_task/detail": detail,
            "agent_task/result_dir": result_dir,
            "agent_task/step_count": step_count,
            "agent_task/is_validation": validate,
            "agent_task/score": score,
        }
        
        # Log summary for this task
        log_prefix = "[VALIDATE]" if validate else "[TRAIN]"
        logger.info(f"{log_prefix} Task {task_id}: status={status}, score={score}, messages={len(messages)}, steps={step_count}")

        is_validation_final = result.get('is_validation', validate)
        
        output = await self._build_output_data_proto(task_id, item, {
            'messages': messages,
            'tools': result.get('tools', None),
            'score': score,
            'status': status,
            'result_dir': result_dir,
            'step_count': step_count,
            'is_validation': is_validation_final,
        }, state, agent_task_metrics)
        
        return output, {
            'valid': self._is_valid(result),
            'status': status,
            'unfinished': status != 'Completed',
            'msg_len': len(messages),
        }
    
    def _is_valid(self, result):
        if len(result['messages']) <= 2:
            return False
        if result['status'] in ["Failed", "Timeout"]:
            return False
        return True