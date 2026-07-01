#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import asyncio
import json
import logging
import os
from datetime import datetime

import torch
import numpy as np
from tensordict import TensorDict
from fastapi import Request
from fastapi.responses import JSONResponse
import aiohttp

from transformers import AutoConfig

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest

from verl.protocol import DataProtoItem
from verl.utils.rrr_utils import extract_routed_experts_from_meta_info
from verl.workers.agentic.base import AgentRegistry
from verl.workers.agentic.swe_agent.swe_agent_base import SWEAgentBase
from verl.workers.agentic.tito.utils import DEFAULT_HASH, dump_messages
from verl.workers.agentic.tito.tito_manager_swe import TokenInTokenOutManagerSWE
from verl.workers.agentic.openai.chat_convert import ChatCompletionConverter


logger = logging.getLogger(__file__)
logger.setLevel(os.getenv('VERL_PPO_LOGGING_LEVEL', 'WARN'))


@AgentRegistry.register("swe_agent")
class SWEAgentTokenInTokenOut(SWEAgentBase):
    """
    Software Engineering (SWE) Agent for handling code-related tasks and interactions.
    Token-In-Token-Out

    SWEAgent-specific Config Options (config.agent.swe_agent):
        listen_port (int): Port for the proxy server (0 for random).
        retry_times (int): Number of times to retry a failed task.
        retry_interval (int): Seconds to wait between retries.
        token_level_bad_patten (None/float): Penalize turns with bad patten.
        check_result_interval (int): Polling interval (seconds) for remote task status.
        ignore_content_type_check (bool): If True, disables content type validation.
        router_url (str): URL of the router server for task creation/result fetching.
        max_turns (int): Maximum number of conversation turns per task.
        client_timeout (int): Timeout (in seconds) for requesting the rollout server default 1800.
        client_connect_timeout (int): Timeout for client connection (seconds).
        bad_patten (bool): If True, penalize tasks with 'Bad' status.
        unfinish_score (int): Score penalty for unfinished tasks.
        tool_call_parser(str): Tool call parser.
    """
    def __init__(self, config, base_url, api_key, model_name, tokenizer):
        """
        Initialize the SWEAgent.

        Args:
            config (DictConfig): Configuration object containing agent, rollout, and data settings.
            base_url (str): Base URL for LB
            api_key (str): API key rollout server.
            model_name (str): Name of the model to use for inference.
            tokenizer: Tokenizer instance for text processing and prompt formatting.
        """
        super().__init__(config, base_url, api_key, model_name, tokenizer)
        self.agent_config = self.config.agent.swe_agent
        self.hf_config = AutoConfig.from_pretrained(config.actor_rollout_ref.model.hf_config)
        self.tool_call_parser = self.agent_config.get("tool_call_parser", None)
        self.enable_return_routed_experts = self.config.actor_rollout_ref.rollout.get("enable_return_routed_experts", False)
        assert self.tool_call_parser is not None, "tool_call_parser must be specified in config"
        self.listen_port = self._find_available_port(self.agent_config.get('listen_port', 0))
        self._ignore_content_type_check = self.agent_config.get('ignore_content_type_check', False)

        self._start_proxy_server()

    def _postprocess_response_into_data(self, tito_manager: TokenInTokenOutManagerSWE, item: DataProtoItem, agent_task_metrics: dict = {}) -> DataProtoItem:
        batch = TensorDict.from_dict({
            "prompts": tito_manager.prompt_ids,
            "responses": tito_manager.response_ids,
            "input_ids": tito_manager.input_ids,  # here input_ids become the whole sentences
            "attention_mask": tito_manager.attention_mask,
            "position_ids": tito_manager.position_ids,
            "response_mask": tito_manager.response_mask,
            "rollout_log_probs": tito_manager.response_logprobs,
            "score": torch.Tensor([tito_manager.reward_score]).to(tito_manager.prompt_ids.device)
        })
        if self.agent_config.get('token_level_bad_patten', None) is not None:
            batch["token_level_penalties"] = tito_manager.token_level_penalties
        meta_info = {}
        meta_info.update(item.meta_info)
        meta_info.update({"metrics": agent_task_metrics})
        if tito_manager.routed_experts is not None:
            meta_info.update({"routed_experts": tito_manager.routed_experts})
        return DataProtoItem(batch=batch, non_tensor_batch=item.non_tensor_batch, meta_info=meta_info)

    async def _build_output_data_proto(
        self, task_id: int, prompt: DataProtoItem, result: dict, state: dict, agent_task_metrics: dict
    ) -> DataProtoItem:
        """
        Assemble the output DataProtoItem from the task result.

        Args:
            task_id (int): The unique task identifier.
            prompt (DataProtoItem): The original input data item.
            result (dict): The result dictionary containing messages, tools, score, etc.
            state (dict): The task state dictionary.
            agent_task_metrics (dict): Metrics related to the agent task.

        Returns:
            DataProtoItem: The packaged output data item.
        """
        tito_manager = state.get("tito_manager", None)
        messages = result['messages'] if 'messages' in result else result.get('message', [])
        messages_length = len(messages)
        validate = state.get("validate", False)
        remote_task_id = state.get("remote_task_id", "")
        if tito_manager is None or result["empty_message"]:
            logger.warning("TONGYI: NOT FOUND tito manager, state:", state)
            tito_manager = await self.dummy_tito_manager(messages, remote_task_id, validate)
        recorded_msg_length, _, _ = tito_manager.get_recorded_message_length(messages)
        if messages_length != recorded_msg_length:
            logger.warning(f"task_status({agent_task_metrics["agent_task/task_status"]}) messages length({messages_length}) not equal to recorded msg length({recorded_msg_length})")
        default_score = 0
        scaffold = prompt.non_tensor_batch['extra_info'].get("scaffold", "openhands")
        try:
            tito_manager.finalize(
                result.get("score", 0),
                self.tokenizer,
                self.agent_config.get('token_level_bad_patten', None),
                messages,
                self.agent_config.get('max_tool_call_nums', 0),
                default_score,
                scaffold,
            )
        except Exception as e:
            dump_messages(tito_manager, messages, remote_task_id, "finalize_exception", self.agent_log_dir)
            raise e
        return self._postprocess_response_into_data(tito_manager, prompt, agent_task_metrics)

    async def dummy_tito_manager(self, messages, remote_task_id, validate):
        logger.warning("WARNING: fail to get tito_manager or result messages is empty, create a dummy manager.")
        chat_request = ChatCompletionRequest(
            messages=messages,
            model="qwen"
        )
        tito_manager = TokenInTokenOutManagerSWE(
            new_line_token_id=self.tokenizer.encode("\n")[0],
            max_prompt_len=self.config.data.max_prompt_length,
            max_response_len=self.config.data.max_response_length,
            max_context_len=self.config.data.max_context_length,
            enable_routed_experts=self.enable_return_routed_experts and not validate,
            hf_config=self.hf_config,
        )
        chat_converter = ChatCompletionConverter(
            tokenizer=self.tokenizer,
            tool_call_parser=self.tool_call_parser,
            tito_manager=tito_manager,
            remote_task_id=remote_task_id,
            agent_log_dir=self.agent_log_dir,
        )
        prompt_msg_items = chat_converter.process_subsequent_request(chat_request, 0)
        tito_manager.add_message_items(prompt_msg_items, DEFAULT_HASH)
        return tito_manager

    async def _forward_chat_completion_request(self, request: Request):
        """
        Forward chat completion requests to the target server.
        
        Args:
            request (Request): FastAPI request object containing the chat completion request
            
        Returns:
            JSONResponse: Response from the target inference server or error response
        """
        request_data = await request.json()
        task_id, try_idx = self._extract_task_id_and_try_idx_from_request(request)
        if task_id >= 0:
            state = self._get_task_state(task_id)
            if state is None:
                logger.warning(f'recv an unexpected request from a finished/cancelled task({task_id=})')
                return JSONResponse(
                    status_code=500,
                    content={"error": f"the task({task_id=} has been already finished or cancelled"}
                )
            if try_idx < state["try_idx"]:
                logger.warning(f'Expired Request with try_idx {try_idx}, current try_idx is {state["try_idx"]}: {request.headers}')
                return JSONResponse(
                    status_code=500,
                    content={"error": "Expired Request with old try_idx"}
                )
            stop_signal = state['stop_signal']
            # TODO(dota.zk): Implement a retry mechanism when collecting history logprobs
            history = state.get('history', [])
            msg_len = len(request_data['messages'])
            for message in request_data['messages']:
                if 'content' not in message:
                    message['content'] = ''
            if len(history) == 0: # turn = 0
                state["first_request_time"] = datetime.now() # record the first request time in last retry
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f'before request task_id={state.get("task_id")} remote_task_id={state.get("remote_task_id")} turns={len(history)} msg_len={msg_len}')
            if stop_signal.is_set():
                logger.warning(f'recv a request from a cancelled task({task_id=})')
                return JSONResponse(
                    status_code=500,
                    content={"error": f"the task({task_id=} has been already cancelled"}
                )
            validate = state.get("validate", False)
            # judge if the first request
            chat_request = ChatCompletionRequest.model_validate(request_data)
            tito_manager: TokenInTokenOutManagerSWE = state.get("tito_manager", None)
            chat_converter: ChatCompletionConverter = state.get("chat_converter", None)
            if tito_manager is None:
                tito_manager = TokenInTokenOutManagerSWE(
                    new_line_token_id=self.tokenizer.encode("\n")[0],
                    max_prompt_len=self.config.data.max_prompt_length,
                    max_response_len=self.config.data.max_response_length,
                    max_context_len=self.config.data.max_context_length,
                    enable_routed_experts=self.enable_return_routed_experts and not validate,
                    hf_config=self.hf_config,
                )
                chat_converter = ChatCompletionConverter(
                    tokenizer=self.tokenizer, 
                    tool_call_parser=self.tool_call_parser,
                    tito_manager=tito_manager,
                    remote_task_id=state.get("remote_task_id", ""),
                    agent_log_dir=self.agent_log_dir,
                )
                state["chat_converter"] = chat_converter
                state["tito_manager"] = tito_manager
            pre_msg_length, pre_routed_experts_length, pre_hash = tito_manager.get_recorded_message_length(request_data['messages'])
            new_msg_items = chat_converter.process_subsequent_request(chat_request, pre_msg_length)
            pre_hash = tito_manager.add_message_items(new_msg_items, pre_hash)
            generate_req_payload = tito_manager.get_generate_request_payload(request_data['messages'])
            sampling_params = state["sampling_params"]
            task_dp_rank = state["task_dp_rank"]
        else:
            logger.warning(f'Failed to extract task_id from request headers: {request.headers}')
            state = None
            return JSONResponse(
                status_code=500,
                content={"error": "Failed to extract task_id from request"}
            )
        start_time = datetime.now()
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
        task = asyncio.create_task(self.run_generate(generate_req_payload["input_ids"], sampling_params, routed_experts_params=routed_experts_params, check_content_type=True, return_origin_resp=True, task_dp_rank=task_dp_rank))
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
            return JSONResponse(
                status_code=500,
                content={"error": f"the task({task_id=} has been already cancelled"}
            )

        try:
            response = chat_converter.build_chat_response(chat_request, data, text)
            state["last_response_time"] = datetime.now()
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f'task_id={task_id} response {response.id} with len {resp.headers.get("Content-Length")} usage {response.usage}')
            self._after_response_from_lb(state, request_data, response, datetime.now() - start_time)
            # update tito_manager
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
            logger.warning(f"task_id={task_id} [Generation error] Failed to parse response as JSON;; response {text}")
            return JSONResponse(
                status_code=500,
                content={"error": "Invalid response format from upstream server"}
            )
