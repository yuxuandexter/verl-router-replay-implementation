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
from datetime import datetime

import asyncio
from fastapi import Request
from fastapi.responses import JSONResponse
import aiohttp

from transformers import AutoConfig

from verl.protocol import DataProtoItem
from verl.utils.rrr_utils import extract_routed_experts_from_meta_info
from verl.utils.lmm_call.oss_utils import OssHelper
from verl.workers.agentic.base import AgentRegistry, collate_agent_data_proto_item
from verl.workers.agentic.cua.cua_tito import CUAAgentTITO
from verl.workers.agentic.cua.utils import save_mm_items, clearup_task_files_to_latest, load_mm_image
from verl.workers.agentic.openai.chat_convert import ChatCompletionConverter
from verl.workers.agentic.tito.utils import dump_messages
from verl.workers.agentic.tito.tito_manager_cua_traj_slicing import TokenInTokenOutManagerCUATrajSlicing
from verl.workers.agentic.cua.cua_base import DEFAULT_SYSTEM_PROMPT

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest


# Configure logger for VERL PPO training
logger = logging.getLogger(__file__)
logger.setLevel(os.getenv('VERL_PPO_LOGGING_LEVEL', 'WARN'))

DEFAULT_COLLAPSED_USER_MESSAGE = {
    "role": "user",
    "content": [
        {
            "type": "text",
            "text": "This screenshot has been collapsed."
        }
    ]
}

@AgentRegistry.register("cua_tito_traj_slicing")
class CUAAgentTITOTrajSlicing(CUAAgentTITO):
    """
    CUA Agent for vision-language models that interfaces with OSWorld server.
    Token-In-Token-Out style with Trajectory Slicing
    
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
        super().__init__(config, base_url, api_key, model_name, tokenizer, processor)
        
        assert self.enable_return_routed_experts is False, "return_routed_experts is not supported yet"
        assert self.config.algorithm.enable_group_filter is False, "group_filter is not supported when using traj slice"

        self.enable_traj_slice = self.agent_config.get("enable_traj_slice", False)
        self.traj_slice_interval = self.agent_config.get("traj_slice_interval", 10)

        assert self.enable_traj_slice is True, "enable_traj_slice must be True when using CUAAgentTITOTrajSlicing"

    async def dummy_tito_manager(self, messages, remote_task_id, validate):
        logger.warning("WARNING: fail to get tito_manager, create a dummy manager.")
        chat_request = ChatCompletionRequest(
            messages=messages,
            model="qwen"
        )
        tito_manager = TokenInTokenOutManagerCUATrajSlicing(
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
        tito_manager.add_message_items(msg_items)
        return tito_manager


    async def _build_output_data_proto(
        self, task_id: int, prompt_item: DataProtoItem, result: dict, state: dict, agent_task_metrics: dict
    ) -> DataProtoItem:
        tito_manager = state.get("tito_manager", None)
        messages_list = result.get("messages", [])
        messages_length = len(messages_list)
        validate = state.get("validate", False)
        remote_task_id = state.get("remote_task_id", "dummy")
        if tito_manager is None or messages_length == 0:
            logger.warning("TONGYI: NOT FOUND tito manager, state:", state)
            messages_list = [{
                "messages": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": "This is an error messages and will not be used."},
                ],
                "collapsed_length": 0,
            }]
            tito_manager = await self.dummy_tito_manager(messages_list[0]["messages"], remote_task_id, validate)

        """
        messages: [
            {"messages": [], "collapsed_length": 10},
            {"messages": [], "collapsed_length": 20},
            {"messages": [], "collapsed_length": 30}
        ]
        """
        # check messages length & record status
        for msgs in messages_list:
            slice_messages = msgs.get("messages", None)
            messages_length = len(slice_messages)
            recorded_msg_length, _ = tito_manager.get_recorded_message_length(slice_messages)
            if messages_length != recorded_msg_length:
                logger.warning(f"task_status({agent_task_metrics["agent_task/task_status"]}) messages length({messages_length}) not equal to recorded msg length({recorded_msg_length})")

        step = prompt_item.meta_info["global_step"]

        clean_task = asyncio.create_task(
            asyncio.to_thread(clearup_task_files_to_latest, self.save_dir, step, remote_task_id)
        )

        try:
            data_proto_items = tito_manager.finalize(
                result.get("score", 0),
                self.tokenizer,
                messages_list,
                self.processor,
                prompt_item,
                validate,
            )
            data_proto_output = await collate_agent_data_proto_item(data_proto_items, self.config)
        except Exception as e:
            for msgs in messages_list:
                dump_messages(tito_manager, msgs["messages"], remote_task_id, "finalize_exception", self.agent_log_dir)
            raise e

        data_proto_output.meta_info.update(prompt_item.meta_info)
        data_proto_output.meta_info.update({"enable_traj_slice": True})

        agent_task_metrics["agent_task/slice_count"] = len(data_proto_output)
        agent_task_metrics = {
            key: value if isinstance(value, list) else [value] 
            for key, value in agent_task_metrics.items()
        }
        data_proto_output.meta_info.update({"metrics": agent_task_metrics})

        await clean_task
        return data_proto_output
    
    def init_tito_manager_and_chat_converter(self, request_data, validate, remote_task_id):
        tito_manager = TokenInTokenOutManagerCUATrajSlicing(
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
        # collasped user message
        # 1. first user message
        first_user_msg = request_data["messages"][1]
        if not isinstance(first_user_msg.get("content"), list):
            filtered_content = first_user_msg.get("content")
        else:
            filtered_content = [item for item in first_user_msg.get("content") if item.get("type") != "image_url"]
        temp_request = ChatCompletionRequest(
            messages=[
                {
                    "role": "user",
                    "content": filtered_content,
                }
            ],
            model="qwen",
        )
        msg_item = chat_converter.process_subsequent_request(temp_request, -1)
        tito_manager.add_message_items(msg_item)
        # 2. following user messages
        temp_request = ChatCompletionRequest(
            messages=[DEFAULT_COLLAPSED_USER_MESSAGE],
            model="qwen",
        )
        msg_item = chat_converter.process_subsequent_request(temp_request, -1)
        tito_manager.add_message_items(msg_item)

        return tito_manager, chat_converter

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
        validate = state.get("validate", False)
        # trajectory slicing params
        messages_collapsed = request_data.pop("messages_collapsed", None)
        save_messages_signal = request_data.pop("save_messages_signal", None)
        collapsed_length = request_data.pop("collapsed_length", None)

        chat_request = ChatCompletionRequest.model_validate(request_data)
        tito_manager: TokenInTokenOutManagerCUATrajSlicing = state.get("tito_manager", None)
        chat_converter: ChatCompletionConverter = state.get("chat_converter", None)
        remote_task_id = state.get("remote_task_id", "dummy")

        if tito_manager is None:
            tito_manager, chat_converter = self.init_tito_manager_and_chat_converter(request_data, validate, remote_task_id)
            state["chat_converter"] = chat_converter
            state["tito_manager"] = tito_manager

        pre_msg_length, pre_routed_experts_length = tito_manager.get_recorded_message_length(request_data['messages'])
        new_msg_items = chat_converter.process_subsequent_request(chat_request, pre_msg_length)

        await self.process_msg_items(new_msg_items)

        tito_manager.add_message_items(new_msg_items)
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

        if self.enable_return_routed_experts and not validate:
            routed_experts_params = {
                "return_routed_experts": self.enable_return_routed_experts,
                "pre_recorded_experts_length": pre_routed_experts_length if not messages_collapsed else 0,
            }
        else:
            routed_experts_params = None

        task = asyncio.create_task(self.run_generate(generate_req_payload["input_ids"], sampling_params, routed_experts_params=routed_experts_params, image_data=images, use_multimodal_tito=True, check_content_type=True, return_origin_resp=True))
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
        result = None

        # init task state
        state = {
            "task_id": task_id,
            "prompt": item,
            "sampling_params": sampling_params,
            "validate": validate,
        }
        self._set_task_state(task_id, state)

        while try_idx < retries:
            try_idx += 1
            if try_idx > 1:
                await asyncio.sleep(self.agent_config.get('retry_interval', 30))
            payload = self._compose_osworld_request(task_id, item, sampling_params, try_idx)
            try:
                remote_task_id = await self._create_remote_task(router_url, payload)
                state['remote_task_id'] = remote_task_id
                logger.debug(f"[CUA Agent] Successfully create remote task {remote_task_id}")
                result = await self._poll_until_finish(router_url, remote_task_id)
                break
            except Exception:
                logger.exception("OSWorld task execution failed, preparing to retry")
                result = None
                continue
        
        self._remove_task_state(task_id)

        if result is None:
            raise RuntimeError("OSWorld task execution failed")
        
        messages = result.get('messages') or []
        status = result.get('status', 'Completed')
        score = result.get('score', 0)
        detail = result.get('detail')
        result_dir = result.get('result_dir')
        step_count = result.get('step_count', 0)

        agent_task_metrics = {
            "agent_task/task_status": status,
            "agent_task/turns_count": step_count, # messages is actually messages_list, which is for traj_slicing
            "agent_task/retry_count": try_idx - 1,
            "agent_task/detail": detail,
            "agent_task/result_dir": result_dir,
            "agent_task/step_count": step_count,
            "agent_task/is_validation": validate,
            "agent_task/score": score,
        }
        
        # Log summary for this task
        log_prefix = "[VALIDATE]" if validate else "[TRAIN]"
        logger.info(f"{log_prefix} Task {task_id}: status={status}, score={score}, slice_count={len(messages)}, steps={step_count}")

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
            'valid': True,
            'status': status,
            'unfinished': status != 'Completed',
            'msg_len': step_count * 2 + 1,
        }