import asyncio
import logging
import os
import random
import traceback
import aiohttp
import uuid
import torch
from datetime import datetime

from abc import ABC, abstractmethod
from typing import Dict, List
from collections import defaultdict

import ray
from transformers import PreTrainedTokenizer
from verl.protocol import DataProtoItem, DataProto, collate_fn as collate_data_proto
from verl.workers.agentic.schemas import ChatAssistantRequest
from verl.utils.agent_utils import RolloutState


logger = logging.getLogger(__file__)
logger.setLevel(os.getenv('VERL_PPO_LOGGING_LEVEL', 'WARN'))


class BaseAgent(ABC):
    """
    Abstract base class for Agent.
    """
    def __init__(self, config, base_url, api_key, model_name, tokenizer, processor=None):
        self.config = config
        self.base_url = base_url
        self.api_key = api_key
        self.model_name = model_name
        self.tokenizer = tokenizer
        self.processor = processor
        self.agent_log_dir = os.path.join(self.config.trainer.default_local_dir, "agent_log")
        self.rollout_state = RolloutState.ACTIVE
        self.rollout_change_time = datetime.now()

        # create inference sem
        self.llm_inference_concurrency = config.agent.llm_inference_concurrency
        self._inference_sem = asyncio.Semaphore(self.llm_inference_concurrency)


    def update_rollout_state(self, state):
        self.rollout_state = state
        self.rollout_change_time = datetime.now()

    def get_sampling_params(self, data: DataProtoItem, rollout_config, agent_config=None) -> dict:
        do_sample = data.meta_info.get('do_sample', True)
        validate = data.meta_info.get('validate', False)

        if validate:
            eval_args = data.meta_info.get('eval_args', {})
            if 'extra_info' in data.non_tensor_batch and len(data.non_tensor_batch['extra_info'].get("eval_args", {})) > 0:
                eval_args = data.non_tensor_batch['extra_info'].get("eval_args", {})
            kwargs = {
                'top_p': eval_args.get('top_p', rollout_config.validate.top_p),
                'top_k': eval_args.get('top_k', rollout_config.validate.top_k),
                'min_p': eval_args.get('min_p', rollout_config.validate.min_p),
                'temperature': eval_args.get('temperature', rollout_config.validate.temperature),
                'repetition_penalty': eval_args.get('repetition_penalty', rollout_config.validate.repetition_penalty),
                'presence_penalty': eval_args.get('presence_penalty', rollout_config.validate.presence_penalty),
                'n': 1,  # we should have duplicated the test data when preparing the data, instead of setting n>1 here
            }
        else:
            kwargs = {
                'top_p': rollout_config.top_p,
                'top_k': rollout_config.top_k,
                'min_p': rollout_config.min_p,
                'temperature': rollout_config.temperature,
                'repetition_penalty': rollout_config.repetition_penalty,
                'presence_penalty': rollout_config.presence_penalty,
                'n': 1,
            }
            if not do_sample:
                kwargs['best_of'] = 1
                kwargs['n'] = 1  # if greedy, only 1 response
            # training-time sampling: do_sample is True

        if agent_config is not None and 'turn_max_length' in agent_config:
            kwargs['max_new_tokens'] = agent_config.turn_max_length
        else:
            kwargs['max_new_tokens'] = rollout_config.response_length
        
        kwargs['stop_token_ids'] = [self.tokenizer.eos_token_id, self.tokenizer.pad_token_id]
        return kwargs

    @abstractmethod
    def _preprocess_data_into_request(self, item: DataProtoItem, **kwargs) -> ChatAssistantRequest:
        """Convert DataProtoItem into Request."""
        pass

    @abstractmethod
    def _postprocess_response_into_data(self, request: ChatAssistantRequest, item: DataProtoItem) -> DataProtoItem:
        """Convert Request into DataProtoItem"""
        pass

    @abstractmethod
    async def single_run(self, item: DataProtoItem) -> tuple[DataProtoItem, dict]:
        """Run agent, and get the final result."""

    async def safe_run(self, item: DataProtoItem) -> tuple[DataProtoItem, dict]:
        """Run agent, handle exception
        """
        try:
            return await self.single_run(item)
        except Exception as e:
            logger.error(f"Error: {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise e

    async def run_generate(self, prompt_ids, sampling_params, routed_experts_params=None, image_data=None, video_data=None, audio_data=None, use_multimodal_tito=None, check_content_type=False, return_origin_resp=False, task_dp_rank=None):
        if sampling_params["max_new_tokens"] <= 0 :
            if return_origin_resp:
                return "", [], [], "length", None, None
            return "", [], [], "length"

        while self.rollout_state == RolloutState.SLEEP:
            await asyncio.sleep(2)
        
        if routed_experts_params is None:
            routed_experts_params = {}

        timeout = aiohttp.ClientTimeout(total=self.agent_config.get('client_timeout', 1800),
                sock_connect=self.agent_config.get('client_connect_timeout', 30))
        
        async with aiohttp.ClientSession(timeout=timeout) as session, self._inference_sem:
            rid = uuid.uuid4().hex
            try:
                return await self._run_generate_impl(session, prompt_ids, sampling_params, routed_experts_params, image_data, video_data, audio_data, use_multimodal_tito, check_content_type, return_origin_resp, rid, task_dp_rank)
            except asyncio.TimeoutError as e:
                logger.error(f'Request timed out rid={rid}')
                if return_origin_resp:
                    return "", [], [], f"client_error: {e}", None, None
                return "", [], [], f"client_error: {e}"
            except aiohttp.ServerTimeoutError as e:
                logger.error(f'Server timeout rid={rid}')
                if return_origin_resp:
                    return "", [], [], f"server_error: {e}", None, None
                return "", [], [], f"server_error: {e}"
            except asyncio.CancelledError:
                logger.info(f'generation has been cancelled rid={rid}')
                await self._abort_generate(session, rid)
                raise

    async def _run_generate_impl(self, session, prompt_ids, sampling_params, routed_experts_params, image_data=None, video_data=None, audio_data=None, use_multimodal_tito=None, check_content_type=False, return_origin_resp=False, rid=None, task_dp_rank=None):
            timeout = aiohttp.ClientTimeout(total=self.agent_config.get('client_timeout', 1800),
                sock_connect=self.agent_config.get('client_connect_timeout', 30))
            json_data = dict(
                input_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                return_logprob=True,
                return_text_in_logprobs=False,
                rid=rid,
                data_parallel_rank=task_dp_rank,
            )
            if use_multimodal_tito is not None:
                json_data["use_multimodal_tito"] = use_multimodal_tito

            if "return_routed_experts" in routed_experts_params:
                json_data['return_routed_experts'] = routed_experts_params["return_routed_experts"]
            if "pre_recorded_experts_length" in routed_experts_params:
                json_data["pre_recorded_experts_length"] = routed_experts_params["pre_recorded_experts_length"]

            async with session.post(
                    url=f"{self.base_url}/generate",
                    headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
                    timeout=timeout,
                    json=json_data,
            ) as resp:
                try:
                    if check_content_type:
                        data = await resp.json(content_type='' if self._ignore_content_type_check else 'application/json')
                    else:
                        data = await resp.json()
                    text = data['text']

                    response_logprobs = []
                    response_ids = []
                    for log_prob, token_ids, _ in data["meta_info"]["output_token_logprobs"]:
                        response_logprobs.append(log_prob)
                        response_ids.append(token_ids)
                    finish_reason = data["meta_info"]["finish_reason"]["type"]
                    if return_origin_resp:
                        return text, response_ids, response_logprobs, finish_reason, resp, data
                    return text, response_ids, response_logprobs, finish_reason
                except aiohttp.ClientError as e:
                    if return_origin_resp:
                        return "", [], [], f"network_error: {e}", resp, None
                    return "", [], [], f"network_error: {e}"
                except (KeyError, IndexError, aiohttp.ContentTypeError) as e:
                    if return_origin_resp:
                        return "", [], [], f"server_parse_error: {e}", resp, None
                    return "", [], [], f"server_parse_error: {e}"
                except Exception as e:
                    if return_origin_resp:
                        return "", [], [], f"unexpected_error: {e}", resp, None
                    return "", [], [], f"unexpected_error: {e}"

    async def _abort_generate(self, session, rid):
        timeout = aiohttp.ClientTimeout(total=10, sock_connect=5)
        async with session.post(url=f"{self.base_url}/abort_request",
                                headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
                                timeout=timeout,
                                json=dict(
                                    rid=rid,
                                ),
                                ) as resp:
            resp_body = await resp.text()
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f'cancel a request {rid=} got response: {resp.status=} {resp_body}')
            return resp.status == 200


class AgentRegistry:
    _agents = {}

    @classmethod
    def register(cls, name: str = None):
        def decorator(agent_class):
            key = name or agent_class.__name__
            cls._agents[key] = agent_class
            return agent_class
        return decorator

    @classmethod
    def get(cls, name: str):
        if name not in cls._agents.keys():
            raise ValueError(f"Only {cls._agents.keys()} are supported in registry, but get {name}")
        return cls._agents.get(name)


class AgentManager:
    """Agent create, lifetime & LB manager."""

    def __init__(self, config, base_url: str, api_key: str, model_name: str, tokenizer: PreTrainedTokenizer, processor=None):
        self.config = config
        self.base_url = base_url
        self.api_key = api_key
        self.model_name = model_name
        self.tokenizer = tokenizer
        self.agent_group: Dict[str, BaseAgent] = {}
        self.processor = processor
        self._rollout_state = RolloutState.ACTIVE

    def create_agent(self, agent_name: str) -> BaseAgent:
        agent_class = AgentRegistry.get(agent_name)

        agent = agent_class(self.config, base_url=self.base_url, api_key=self.api_key,
                            model_name=self.model_name, tokenizer=self.tokenizer, processor=self.processor)
        logger.info(f"[agent] Create {agent_name} local agent successfully.")

        return agent

    def get_agent_from_name(self, agent_name) -> BaseAgent:
        agent = self.agent_group.get(agent_name, None)
        if agent is None:
            agent = self.create_agent(agent_name)
            agent.update_rollout_state(self._rollout_state)
            self.agent_group[agent_name] = agent
        return agent

    def get_agent_from_item(self, item: DataProtoItem) -> BaseAgent:
        agent_name = item.meta_info.get('agent_name', 'simple_assistant')
        if 'swebench' in item.non_tensor_batch['data_source']:
            # swe_agent is for swe_agent token-in-token-out
            agent_name = "swe_agent"
        if 'osworld' in item.non_tensor_batch['data_source']:
            agent_name = "cua_tito"
            if self.config.agent.cua_tito.get("enable_traj_slice", False):
                agent_name = "cua_tito_traj_slicing"

        return self.get_agent_from_name(agent_name)

    def update_rollout_state(self, state):
        self._rollout_state = state
        for k, agent in self.agent_group.items():
            agent.update_rollout_state(state)

def save_routed_experts(item: DataProtoItem, config):
    validate = item.meta_info.get("validate", False)
    global_step = item.meta_info.get("global_step", 0)
    routed_experts = item.meta_info.get("routed_experts", None)
    uid = item.non_tensor_batch["traj_uid"]
    if routed_experts is not None and not validate:
        save_dir = f"{config.actor_rollout_ref.rollout.select_expert_save_dir}/global_step_{global_step}/{uid}"
        os.makedirs(save_dir, exist_ok=True)
        torch.save(routed_experts, f"{save_dir}/ids.pt")

async def collate_agent_data_proto_item(x: list['DataProtoItem'], config):
    # save routed_experts
    tasks = [asyncio.to_thread(save_routed_experts, item, config) for item in x]
    await asyncio.gather(*tasks)

    data_proto_output = collate_data_proto(x)
    # aggregate metrics
    aggregated_metrics = defaultdict(list)
    for data in x:
        metrics = data.meta_info.get("metrics", {})
        for key, value in metrics.items():
            if isinstance(value, list):
                aggregated_metrics[key].extend(value)
            else:
                aggregated_metrics[key].append(value)
                
    data_proto_output.meta_info={"metrics": aggregated_metrics}
    if config.actor_rollout_ref.rollout.enable_return_routed_experts:
        data_proto_output.meta_info.update({"replay_rollout_experts": True})
    return data_proto_output

async def collate_agent_data(x, config):
    if isinstance(x[0], DataProtoItem):
        return await collate_agent_data_proto_item(x, config)
    elif isinstance(x[0], DataProto):
        return DataProto.concat(x)
    else:
        raise NotImplementedError(f"data type '{type(x[0])}' is not supported")

@ray.remote
class AgentWorker:
    """Agent worker, run on a single ray actor."""

    def __init__(
        self,
        config, base_url: str, api_key: str, model_name: str, tokenizer: PreTrainedTokenizer,
        agent_type: str = "auto",
        over_sampling_manager=None,
        processor=None,
    ):
        self.agent_manager = AgentManager(
            config,
            base_url,
            api_key,
            model_name,
            tokenizer,
            processor
        )
        self.config = config
        self.agent_type = agent_type
        self.over_sampling_manager = over_sampling_manager

        from concurrent.futures import ThreadPoolExecutor
        # create threadpoolexecutor, max_workers should > max(train_samples_per_step,valid_samples)/num_agent_workers
        # otherwise it will block running_req of rollout when using to_thread
        asyncio_executor_workers = config.agent.get("asyncio_executor_workers", 150)
        executor = ThreadPoolExecutor(max_workers=asyncio_executor_workers)
        asyncio_create_task_concurrency = config.agent.get("asyncio_create_task_concurrency", -1)
        if asyncio_create_task_concurrency > 0:
            self.semaphore = asyncio.Semaphore(asyncio_create_task_concurrency)
        else:
            from contextlib import nullcontext
            self.semaphore = nullcontext()

        # set default executor
        loop = asyncio.get_running_loop()
        loop.set_default_executor(executor)
        logger.info(f"set asyncio default executor {asyncio_executor_workers=}, {asyncio_create_task_concurrency=}")


    def __repr__(self):
        if not hasattr(self, '_display_name_'):
            import socket
            pod_name = os.getenv('KUBERNETES_POD_NAME')
            self._display_name_ = f'AgentWorker(pod={pod_name or socket.gethostname()})'
        return self._display_name_

    def update_rollout_state(self, state: RolloutState):
        self.agent_manager.update_rollout_state(state)

    async def generate_sequences(self, batch: DataProto) -> DataProto:
        if self.over_sampling_manager is not None:
            return await self.generate_sequences_with_over_sampling(batch)

        futures = []
        for item in batch:
            fut = self.run_without_over_sampling(item)
            futures.append(fut)

        outputs = await asyncio.gather(*futures)

        return await collate_agent_data(list(outputs), self.config)

    async def generate_sequences_with_over_sampling(self, batch: DataProto) -> DataProto:
        futures = []
        for item in batch:
            futures.append(self.run_with_over_sampling(item))

        outputs = await asyncio.gather(*futures)
        outputs = [x for x in outputs if x is not None]
        if len(outputs) == 0:
            return None
        return await collate_agent_data(outputs, self.config)

    def _get_agent(self, item: DataProtoItem) -> BaseAgent:
        if self.agent_type == "auto":
            return self.agent_manager.get_agent_from_item(item)
        return self.agent_manager.get_agent_from_name(self.agent_type)

    async def run_without_over_sampling(self, item: DataProtoItem) -> DataProtoItem:
        agent = self._get_agent(item)
        async with self.semaphore:
            result, _ = await agent.safe_run(item)
        return result

    async def run_with_over_sampling(self, item: DataProtoItem) -> DataProtoItem:
        """
        Run a single agent task with over-sampling protection:
        cancel if the sample has already met its required trajectory count.
        """
        agent = self._get_agent(item)
        validate = item.meta_info.get('validate', False)
        if validate:
            return await self.run_without_over_sampling(item)

        async with self.semaphore:
            task = asyncio.create_task(agent.safe_run(item))
            sample_uid = item.non_tensor_batch['uid']
            traj_uid = item.non_tensor_batch['traj_uid']

            while not task.done():
                # check every 5~8 seconds whether should continue
                await asyncio.sleep(5 + random.randint(0, 3))
                if task.done():
                    break
                if not await self.over_sampling_manager.should_generate.remote(sample_uid, traj_uid):
                    task.cancel()
                    logger.info(
                        "TONGYI: Over-sampling: Cancelling redundant trajectory for sample '%s' (traj='%s')",
                        sample_uid, traj_uid
                    )
                    return None
            try:
                result, oversampling_state = await task
            except Exception as e:
                logger.error(
                    "Unexpected error during generation for sample '%s' (traj='%s'): %s",
                    sample_uid, traj_uid, e, exc_info=True
                )
                return None
            await self.over_sampling_manager.add_trajectory.remote(sample_uid, traj_uid, **oversampling_state)
        return result
