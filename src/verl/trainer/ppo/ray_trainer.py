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
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import os
import uuid
import json
import shutil
import threading
import time
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Type, Dict, Optional
from copy import deepcopy
from collections import Counter, defaultdict
from pathlib import Path
import random
import gc

import ray
import numpy as np
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayResourcePool, RayWorkerGroup, RayClassWithInitArgs
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.metric_utils import bootstrap_metric, calc_maj_val, process_validation_metrics, compute_data_metrics, \
    compute_timing_metrics, compute_throughout_metrics, compute_agent_metrics, _compute_response_info, compute_pr_metrics, \
    compute_metrics_for_jobs
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, get_checkpoint_tracker_filename
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
from verl.utils.tracking import ValidationGenerationsLogger
from verl.utils.metrics.code_switch import check_zh_text, compute_zh_ratio_metrics
from verl.utils.metrics.distinct_ngram import calculate_diversity_async
from verl.utils.agent_utils import get_generation_turn_count, get_have_tool_call
from verl.utils.agent_utils import RolloutState
from verl.utils.py_functional import to_numpy_object_array
from verl.utils.mem_utils import print_memory_info
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from verl.workers.rollout.partial_rollout import create_pr_controller
from verl.workers.reward_manager.unieval import compute_unieval_reward, compute_unieval_reward_async, get_task_metric_names

WorkerType = Type[Worker]

class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """
    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """
    GAE = 'gae'
    GRPO = 'grpo'
    REINFORCE_PLUS_PLUS = 'reinforce_plus_plus'
    REMAX = 'remax'
    RLOO = 'rloo'
    GRPO_OVERTHINKING = 'grpo_overthinking'


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    Mapping
    """
    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1 that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes,
                                            use_gpu=True,
                                            max_colocate_count=1,
                                            name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool
        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        def _get_gpu_nums():
            node_available_resources = ray.state.available_resources_per_node()
            node_available_gpus = {node: node_info.get('GPU', 0) for node, node_info in node_available_resources.items()}

            # check total required gpus can be satisfied
            total_available_gpus = sum(node_available_gpus.values())
            total_required_gpus = sum(
                [num_gpus for process_on_nodes in self.resource_pool_spec.values() for num_gpus in process_on_nodes])
            return total_available_gpus, total_required_gpus

        total_available_gpus, total_required_gpus = _get_gpu_nums()
        for i in range(60): # Max wait 300 seconds, Because DLC worker might be slow to start
            if total_available_gpus < total_required_gpus:
                time.sleep(5)
                print(f"Waiting [{i * 5}s]for GPU resources to be available. \
                    Total available GPUs: {total_available_gpus}, Total required GPUs: {total_required_gpus}")
                total_available_gpus, total_required_gpus = _get_gpu_nums()
            else:
                break

        if total_available_gpus < total_required_gpus:
            raise ValueError(
               f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}")

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get('GPU', 0) for node, node_info in node_available_resources.items()}
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(
                    f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes} cannot be satisfied in this ray cluster"
                )


import torch
from verl.utils.torch_functional import masked_mean


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty='kl'):
    responses = data.batch['responses']
    response_length = responses.size(1)
    token_level_scores = data.batch['token_level_scores']
    batch_size = data.batch.batch_size[0]
    attention_mask = data.batch['attention_mask']
    if 'response_mask' in data.batch.keys():
        response_mask = data.batch['response_mask']
    else:
        response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    if 'ref_log_prob' in data.batch.keys():
        kld = core_algos.kl_penalty(data.batch['old_log_probs'], data.batch['ref_log_prob'],
                                    kl_penalty=kl_penalty)  # (batch_size, response_length)
        kld = kld * response_mask
        beta = kl_ctrl.value
    else:
        beta = 0
        kld = torch.zeros_like(response_mask, dtype=torch.float32)

    if beta == 0:
        token_level_rewards = token_level_scores
    else:
        token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch['token_level_rewards'] = token_level_rewards

    metrics = {'critic/kl': current_kl, 'critic/kl_coeff': beta}

    return data, metrics

def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1, divide_by_std=True, length_penalty_coeff_high=0.0, length_penalty_coeff_low=0.0,
                      high_entropy_proportion_hard=1.0, high_entropy_proportion_easy=1.0, end_thinking_token_id: int = 151668, only_thinking_penalty=True, acc_threshold=1.0,
                      target_negative_ratio=0.5, balance_negative_samples=False, use_optimal_reward_baseline=False, normalize_adv=False, meta_info=None):
    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        values = data.batch['values']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        if 'response_mask' in data.batch.keys():
            response_mask = data.batch['response_mask']
        else:
            response_mask = attention_mask[:, -response_length:]
        token_level_rewards = data.batch['token_level_rewards']
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=token_level_rewards,
            values=values,
            eos_mask=response_mask,
            gamma=gamma,
            lam=lam,
            divide_by_std=divide_by_std,
        )
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == AdvantageEstimator.GRPO:
        token_level_rewards = data.batch['token_level_rewards']
        token_level_penalties = data.batch.get('token_level_penalties', None)
        index = data.non_tensor_batch['uid']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        if meta_info is not None:
            history_score_dict = {uid: meta_info[uid]['reward_list'] for uid in index}
        else:
            history_score_dict = None
        if 'response_mask' in data.batch.keys():
            response_mask = data.batch['response_mask']
        else:
            response_mask = attention_mask[:, -response_length:]

        non_tensor_batch = data.non_tensor_batch
        raw_unique_tasks = non_tensor_batch["raw_unique_tasks"][0]
        unique_tasks = non_tensor_batch["unique_tasks"][0]
        task_dict = {x: y for x, y in zip(unique_tasks, raw_unique_tasks)}  # task_dict is a dict of task_id to task_name
        tasks = data.batch['task']
        tasks = [task_dict[x.item()] for x in tasks]

        advantages, returns, per_task_stats = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=token_level_rewards, eos_mask=response_mask, index=index, divide_by_std=divide_by_std,
            history_score_dict=history_score_dict,
            token_level_penalties=token_level_penalties,
            target_negative_ratio=target_negative_ratio,
            balance_negative_samples=balance_negative_samples,
            tasks=tasks,
            use_optimal_reward_baseline=use_optimal_reward_baseline,
            normalize_adv=normalize_adv
        )
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
        data.meta_info['per_task_stats'] = per_task_stats
    elif adv_estimator == AdvantageEstimator.GRPO_OVERTHINKING:
        token_level_rewards = data.batch['token_level_rewards']
        token_level_penalties = data.batch.get('token_level_penalties', None)
        index = data.non_tensor_batch['uid']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]
        entropy = data.batch['old_entropy']
        advantages, returns, length_penalties, proportion_over_acc_threshold = core_algos.compute_grpo_overthinking_outcome_advantage(
            token_level_rewards=token_level_rewards, token_level_penalties=token_level_penalties,
            eos_mask=response_mask, responses=responses, entropy=entropy, index=index, 
            end_thinking_token_id=end_thinking_token_id, only_thinking_penalty=only_thinking_penalty,
            length_penalty_coeff_high=length_penalty_coeff_high, length_penalty_coeff_low=length_penalty_coeff_low,
            high_entropy_proportion_hard=high_entropy_proportion_hard, high_entropy_proportion_easy=high_entropy_proportion_easy,
            divide_by_std=divide_by_std, acc_threshold=acc_threshold,
        )
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
        data.batch['length_penalties'] = length_penalties
        data.meta_info['proportion_over_acc_threshold'] = proportion_over_acc_threshold
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        token_level_rewards = data.batch['token_level_rewards']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        if 'response_mask' in data.batch.keys():
            response_mask = data.batch['response_mask']
        else:
            response_mask = attention_mask[:, -response_length:]
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=token_level_rewards, eos_mask=response_mask, gamma=gamma, divide_by_std=divide_by_std)
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        token_level_rewards = data.batch['token_level_rewards']
        index = data.non_tensor_batch['uid']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        if 'response_mask' in data.batch.keys():
            response_mask = data.batch['response_mask']
        else:
            response_mask = attention_mask[:, -response_length:]

        reward_baselines = data.batch['reward_baselines']

        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=token_level_rewards,
            reward_baselines=reward_baselines,
            eos_mask=response_mask,
        )

        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        token_level_rewards = data.batch['token_level_rewards']
        index = data.non_tensor_batch['uid']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        if 'response_mask' in data.batch.keys():
            response_mask = data.batch['response_mask']
        else:
            response_mask = attention_mask[:, -response_length:]
        advantages, returns = core_algos.compute_rloo_outcome_advantage(token_level_rewards=token_level_rewards,
                                                                        eos_mask=response_mask,
                                                                        index=index)
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    else:
        raise NotImplementedError
    return data

def reduce_metrics(metrics: dict):
    for key, val in metrics.items():
        if "actor/" in key and "min_real" in key:
            metrics[key] = np.nanmin(val)
        elif "actor/" in key and "max_real" in key:
            metrics[key] = np.nanmax(val)
        else:
            metrics[key] = np.nanmean(val)
    return metrics


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    import sys
    print(f"timer {name} start", flush=True, file=sys.stderr)
    print_memory_info(f"{name} start")
    with Timer(name=name, logger=None) as timer:
        yield
    timing_raw[name] = timer.last
    print_memory_info(f"{name} end")
    print(f"timer {name} end", flush=True, file=sys.stderr)


class RayPPOTrainer(object):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(self,
                 config,
                 tokenizer,
                 role_worker_mapping: dict[Role, WorkerType],
                 resource_pool_manager: ResourcePoolManager,
                 ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
                 processor=None,
                 reward_fn=None,
                 val_reward_fn=None):

        # assert torch.cuda.is_available(), 'cuda must be available on driver'

        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        zh_token_ids = []
        zh_decoded_tokens = []
        for token, token_id in tokenizer.get_vocab().items():
            decoded_token = tokenizer.decode([token_id])
            if check_zh_text(decoded_token):
                zh_token_ids.append(token_id)
                zh_decoded_tokens.append(decoded_token)
        # 打印数量和几个case
        print(f"zh token_ids num: {len(zh_token_ids)}")
        print(f"example zh token_ids: {zh_token_ids[:20]}")
        print(f"example zh tokens: {zh_decoded_tokens[:20]}")
        self.zh_token_ids_tensor = torch.tensor(zh_token_ids, dtype=torch.long)

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, 'Currently, only support hybrid engine'

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f'{role_worker_mapping.keys()=}'

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self._stage_resume_done = False
        self.validation_generations_logger = ValidationGenerationsLogger()

        # define KL control
        if self.use_reference_policy:
            if config.algorithm.kl_ctrl.type == 'fixed':
                self.kl_ctrl = core_algos.FixedKLController(kl_coef=config.algorithm.kl_ctrl.kl_coef)
            elif config.algorithm.kl_ctrl.type == 'adaptive':
                assert config.algorithm.kl_ctrl.horizon > 0, f'horizon must be larger than 0. Got {config.critic.kl_ctrl.horizon}'
                self.kl_ctrl = core_algos.AdaptiveKLController(init_kl_coef=config.algorithm.kl_ctrl.kl_coef,
                                                               target_kl=config.algorithm.kl_ctrl.target_kl,
                                                               horizon=config.algorithm.kl_ctrl.horizon)
            else:
                raise NotImplementedError
        else:
            self.kl_ctrl = core_algos.FixedKLController(kl_coef=0.)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
                AdvantageEstimator.GRPO, AdvantageEstimator.REINFORCE_PLUS_PLUS, AdvantageEstimator.REMAX,
                AdvantageEstimator.RLOO, AdvantageEstimator.GRPO_OVERTHINKING
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError
        
        if self.config.offline_eval.get("enable", False):
            test_freq = self.config.trainer.test_freq
            save_freq = self.config.trainer.save_freq
            assert test_freq % save_freq == 0, f"[offline_eval]: test_freq must be divisible by save_freq. Got {test_freq} and {save_freq}"
            self.dlc_job_id = os.getenv("DLC_JOB_ID", None)
            assert self.dlc_job_id is not None, f"[offline_eval]: DLC_JOB_ID must be set. Please make sure you are running on DLC."

        self._load_config_for_resume_stage()
        self._validate_config()
        self._create_dataloader()
        self.clean_global_step_data_thread = {}

    def _validate_config(self):
        config = self.config
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        if not config.rollout_service.enable:
            assert real_train_batch_size % n_gpus == 0, \
                f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            if mbs is None and mbs_per_gpu is None:
                raise ValueError(f"[{name}] Please set at least one of '{name}.micro_batch_size' or "
                                 f"'{name}.micro_batch_size_per_gpu'.")

            if mbs is not None and mbs_per_gpu is not None:
                raise ValueError(f"[{name}] You have set both '{name}.micro_batch_size' AND "
                                 f"'{name}.micro_batch_size_per_gpu'. Please remove '{name}.micro_batch_size' "
                                 f"because only '*_micro_batch_size_per_gpu' is supported (the former is deprecated).")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(config.actor_rollout_ref.actor.ppo_micro_batch_size,
                                     config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                                     "actor_rollout_ref.actor")

            # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                                     config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                                     "actor_rollout_ref.ref")

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                                     config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                                     "actor_rollout_ref.rollout")

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu,
                                     "critic")

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu,
                                     "reward_model")

        # Actor
        # if NOT dynamic_bsz, we must ensure:
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            sp_size = config.actor_rollout_ref.actor.get('ulysses_sequence_parallel_size', 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus
        
        # ref
        # if not use_ref_model, kl loss should be false
        if not config.actor_rollout_ref.use_ref_model:
            assert config.actor_rollout_ref.actor.use_kl_loss == False

        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            sp_size = config.critic.get('ulysses_sequence_parallel_size', 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == 'fsdp':
            if config.actor_rollout_ref.actor.get('ulysses_sequence_parallel_size', 1) > 1 or \
                    config.actor_rollout_ref.ref.get('ulysses_sequence_parallel_size', 1) > 1:
                assert config.actor_rollout_ref.model.use_remove_padding, \
                    "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."

        if self.use_critic and config.critic.strategy == 'fsdp':
            if config.critic.get('ulysses_sequence_parallel_size', 1) > 1:
                assert config.critic.model.use_remove_padding, \
                    "When using sequence parallelism for critic, you must enable `use_remove_padding`."
        
        if self.config.algorithm.get('enable_zh_token_ids_penalty', False):
            assert self.config.algorithm.adv_estimator == AdvantageEstimator.GRPO or self.config.algorithm.adv_estimator == AdvantageEstimator.GRPO_OVERTHINKING, \
                f"zh_token_ids_penalty currently only support GRPO and GRPO_OVERTHINKING. Got {self.config.algorithm.adv_estimator}."

        # rollout service
        if config.rollout_service.enable:
            assert self.config.actor_rollout_ref.rollout.name in ['vllm_server', 'sglang_server'], \
                "rollout service requires config.actor_rollout_ref.rollout.name in ['vllm_server', 'sglang_server']"

        if config.trainer.enable_overlap_next_rollout:
            assert config.rollout_service.enable, (
                "`trainer.enable_overlap_next_rollout` requires `rollout_service.enable=True` "
                "to asynchronously generate rollouts in the background."
            )
            assert not self.config.actor_rollout_ref.rollout.partial_rollout.enable, (
                "`trainer.enable_overlap_next_rollout` requires `actor_rollout_ref.rollout.partial_rollout.enable=False` "
                "to asynchronously generate rollouts in the background."
            )

        assert self.config.actor_rollout_ref.rollout.over_sampling.n >= self.config.actor_rollout_ref.rollout.n, (
            f'the actor_rollout_ref.rollout.over_sampling.n({self.config.actor_rollout_ref.rollout.over_sampling.n}) '
            f'should be greater than actor_rollout_ref.rollout.n({self.config.actor_rollout_ref.rollout.n})'
        )

        if self.enable_resume_adv is True and config.actor_rollout_ref.actor.reuse_selected_experts is True:
            raise AssertionError(
                "Cannot resume advantage when `actor_rollout_ref.actor.reuse_selected_experts=True`. "
                "Please set `trainer.use_stage_resume=generation`."
            )

        # partial rollout
        if config.actor_rollout_ref.rollout.partial_rollout.enable:
            assert (
                config.actor_rollout_ref.rollout.over_sampling.n == config.actor_rollout_ref.rollout.n
            ), (
                f"partial rollout not compatible with over sampling, while "
                f"{config.actor_rollout_ref.rollout.over_sampling.n} != {config.actor_rollout_ref.rollout.n}"
            )

        # over sampling
        if config.actor_rollout_ref.rollout.over_sampling.n > config.actor_rollout_ref.rollout.n:
            assert config.rollout_service.enable, "over sampling needs to enable rollout_service."

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self):
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
        self.train_dataset = RLHFDataset(jsonl_files=self.config.data.train_files,
                                         tokenizer=self.tokenizer,
                                         processor=self.processor,
                                         prompt_key=self.config.data.prompt_key,
                                         max_prompt_length=self.config.data.max_prompt_length,
                                         filter_prompts=True,
                                         return_raw_chat=self.config.data.get('return_raw_chat', False),
                                         truncation=self.config.data.get('truncation', 'error'), 
                                         lazy_process_data=self.config.data.get('lazy_process_data', False))
        # use sampler for better ckpt resume
        if self.config.trainer.train_shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get('seed', 1))
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        self.train_dataloader = DataLoader(dataset=self.train_dataset,
                                                   batch_size=self.config.data.gen_batch_size,
                                                   num_workers=self.config.data.num_workers,
                                                   drop_last=True,
                                                   collate_fn=collate_fn,
                                                   sampler=sampler)

        self.val_dataset = RLHFDataset(jsonl_files=self.config.data.val_files,
                                       tokenizer=self.tokenizer,
                                       processor=self.processor,
                                       prompt_key=self.config.data.prompt_key,
                                       max_prompt_length=self.config.data.max_prompt_length,
                                       filter_prompts=True,
                                       return_raw_chat=self.config.data.get('return_raw_chat', False),
                                       truncation=self.config.data.get('truncation', 'error'), 
                                       lazy_process_data=self.config.data.get('lazy_process_data', False))
        self.val_dataloader = DataLoader(
            dataset=self.val_dataset,
            # Validation datasets are sent to inference engines as a whole batch,
            # which will schedule the memory themselves.
            batch_size=len(self.val_dataset) if self.config.data.val_batch_size is None else self.config.data.val_batch_size,
            num_workers=self.config.data.num_workers,
            shuffle=self.config.trainer.val_shuffle,
            drop_last=False,
            collate_fn=collate_fn)

        assert len(self.train_dataloader) >= 1
        assert len(self.val_dataloader) >= 1

        print(f'Size of train dataloader: {len(self.train_dataloader)}')
        print(f'Size of val dataloader: {len(self.val_dataloader)}')

        # inject total_training_steps to actor/critic optim_config. This is hacky.
        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f'Total training steps: {self.total_training_steps}')

        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps


    def _get_next_val_batch(self, epoch, global_steps):
        if self.val_data_iter is None:
            self.val_data_iter = iter(self.val_dataloader)

        try:
            test_batch = DataProto.from_single_dict(next(self.val_data_iter))
        except StopIteration:
            self.val_data_iter = iter(self.val_dataloader)
            test_batch = DataProto.from_single_dict(next(self.val_data_iter))

        test_batch.non_tensor_batch['traj_uid'] = np.array([str(i) for i in range(len(test_batch.batch))],
                                                           dtype=object)
        test_batch.meta_info['global_step'] = global_steps
        # we only do validation on rule-based rm
        if self.config.reward_model.enable and test_batch[0].non_tensor_batch['reward_model']['style'] == 'model':
            return None, None
        # we assume that all examples in a batch share the same eval_args
        # TODO(suyang.fy): group test batch by eval_args.
        eval_args = test_batch[0].non_tensor_batch['job'].get('eval_args', {})
        if self.config.data.lazy_process_data:
            test_gen_batch = test_batch
        else:
            test_gen_batch = test_batch.pop(
                batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                non_tensor_batch_keys=['messages', 'job', 'data_source', 'extra_info', 'traj_uid'],
            )

        test_gen_batch.meta_info = {
            'eos_token_id': self.tokenizer.eos_token_id,
            'pad_token_id': self.tokenizer.pad_token_id,
            'recompute_log_prob': False,
            'do_sample': True,
            'validate': True,
            'eval_args': eval_args,
            'global_step': global_steps,
        }
        return test_batch, test_gen_batch

    @torch.no_grad()
    def _validate(self):
        reward_tensor_lst = []
        data_source_lst = []
        response_length_lst = []

        # Lists to collect samples for the table
        all_task_lst = []
        jobs_lst = []

        self.val_query_sample_list_pool = []
        max_response_length = None
        metric_dict = {}

        tensor_output_gen_batch_metrics = {}

        for batch_idx in range(len(self.val_dataloader)):
            if self.next_val_batch_info is not None:
                test_batch, test_gen_batch, test_gen_batch_future = self.next_val_batch_info
                test_output_gen_batch = self._wait_rollout_result(test_gen_batch_future)
                self.next_val_batch_info = None
            else:
                test_batch, test_gen_batch = self._get_next_val_batch(self.epoch, self.global_steps)
                if test_batch is None:
                    return {}
                if self.config.rollout_service.enable:
                    # pad will cause job modification race condition due to shallow copy, omiting
                    test_output_gen_batch = self._submit_actor_rollout(test_gen_batch)
                else:
                    # pad to be divisible by dp_size
                    test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
                    test_output_gen_batch_padded = self._submit_actor_rollout(test_gen_batch_padded)
                    # unpad
                    test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            if 'multi_modal_inputs' in test_output_gen_batch.non_tensor_batch:
                del test_output_gen_batch.non_tensor_batch['multi_modal_inputs']
            test_batch = test_batch.union(test_output_gen_batch)

            response_info = _compute_response_info(test_batch)
            response_length = response_info['response_length']
            response_length_lst.extend(response_length.tolist())
            max_response_length = test_batch.batch['responses'].shape[-1]

            # evaluate using reward_function
            reward_tensor, task_list, _, jobs, _ = self.val_reward_fn(test_batch, is_test=True)
            reward_tensor = reward_tensor.sum(-1).cpu()
            all_task_lst.extend(task_list)
            jobs_lst.extend(list(jobs))

            reward_tensor_lst.append(reward_tensor)

            data_sources = test_batch.non_tensor_batch.get('task', ['unknown'] * reward_tensor.shape[0])
            data_sources = [source.split("/")[0] for source in data_sources]
            data_sources = test_batch.non_tensor_batch.get('data_source', data_sources)
            data_source_lst.append(data_sources)

            # save logs
            test_batch.batch['sample_level_scores'] = reward_tensor
            self.val_query_sample_list_pool = self._reformat_sample_list(test_batch)

            tensor_output_gen_batch_metrics.update(test_output_gen_batch.meta_info.pop("metrics", {}))
            self._save_query_samples(split="val", is_first_save=(batch_idx==0))

            del test_gen_batch
            del test_output_gen_batch
            del test_batch

        reward_tensor = torch.cat(reward_tensor_lst, dim=0)  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)
        response_lengths = np.array(response_length_lst)

        agent_metrics = compute_agent_metrics(tensor_output_gen_batch_metrics, is_test=True)
        metric_dict.update(agent_metrics)

        all_jobs = np.array(jobs_lst)
        compute_metrics_for_jobs(all_jobs, metric_dict, all_task_lst, reward_tensor, is_test=True)

        assert reward_tensor.shape[0] == len(all_task_lst), f"{reward_tensor.shape[0]=}, {len(all_task_lst)=}"
        assert len(all_task_lst) == len(jobs_lst), f"{len(all_task_lst)=}, {len(jobs_lst)=}"
        assert len(jobs_lst) == data_sources.shape[0], f"{len(jobs_lst)=}, {data_sources.shape[0]=}"
        assert len(jobs_lst) == response_lengths.shape[0], f"{len(jobs_lst)=}, {response_lengths.shape[0]=}"

        # record response length basd on data source
        data_source_response_length = defaultdict(list)
        for i, response_length in enumerate(response_lengths):
            data_source = data_sources[i]
            data_source_response_length[data_source].append(response_length)

        for data_source, response_lengths in data_source_response_length.items():
            metric_dict[f'val/{data_source}/response_length/mean'] = np.mean(response_lengths)
            metric_dict[f'val/{data_source}/response_length/max'] = np.max(response_lengths)
            metric_dict[f'val/{data_source}/response_length/min'] = np.min(response_lengths)
            if max_response_length:
                metric_dict[f'val/{data_source}/response_length/clip_ratio'] = np.equal(response_lengths, max_response_length).mean()

        return metric_dict

    def init_workers(self):
        """Init resource pool and worker group"""
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.ActorRollout],
                                                     config=self.config.actor_rollout_ref,
                                                     role='actor_rollout')
            self.resource_pool_to_cls[resource_pool]['actor_rollout'] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]['critic'] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy],
                                                  config=self.config.actor_rollout_ref,
                                                  role='ref')
            self.resource_pool_to_cls[resource_pool]['ref'] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]['rm'] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`. Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        self.wg_dicts = []
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            # keep the referece of WorkerDict to support ray >= 2.31. Ref: https://github.com/ray-project/ray/pull/45699
            self.wg_dicts.append(wg_dict)

        if self.use_critic:
            self.critic_wg = all_wg['critic']
            self.critic_wg.init_model()

        if self.use_reference_policy:
            self.ref_policy_wg = all_wg['ref']
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg['rm']
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg['actor_rollout']
        self.actor_rollout_wg.init_model()

        # use adam optimizer to update entropy_loss coef
        self.entropy_control = self.config.actor_rollout_ref.actor.entropy_control
        assert self.entropy_control in ['fix', 'adaptive', 'two_stage']
        self.init_entropy_coef = self.config.actor_rollout_ref.actor.entropy_coeff
        self.target_entropy = self.config.actor_rollout_ref.actor.target_entropy
        self.log_ent_coef = torch.log(torch.ones(1, device='cpu') * self.init_entropy_coef).requires_grad_(True)
        self.entropy_coef_bias = self.config.actor_rollout_ref.actor.entropy_coef_bias
        self.adaptive_begin = True if self.entropy_control == 'adaptive' else False
        self.ent_coef_optimizer = torch.optim.Adam([self.log_ent_coef],
                                                   lr=self.config.actor_rollout_ref.actor.entropy_coef_lr,
                                                   betas=(self.config.actor_rollout_ref.actor.entropy_optim.beta1,
                                                          self.config.actor_rollout_ref.actor.entropy_optim.beta2))
        # create rollout controller
        if self.config.rollout_service.enable:
            self._create_rollout_service()

        # enable partial rollout
        if self.config.actor_rollout_ref.rollout.partial_rollout.enable:
            self.pr_controller = create_pr_controller(
                config=self.config,
                tokenizer=self.tokenizer,
                worker_group=self.actor_rollout_wg,
            )

    def _create_rollout_service(self):
        """create rollout service."""

        addresses = self.actor_rollout_wg.get_rollout_address()

        from verl.workers.rollout.rollout_service import RolloutServiceController

        self.rollout_controller = RolloutServiceController.from_config(
            config=self.config,
            worker_addresses=[
                address for address in addresses if address is not None
            ],
            tokenizer=self.tokenizer,
            processor=self.processor,
        )

    def _submit_actor_rollout(self, batch: DataProto) -> DataProto:
        if self.config.rollout_service.enable:
            if not self.config.rollout_service.debug_run:
                self.actor_rollout_wg.wakeup_worker()
                self.rollout_controller.update_rollout_state(RolloutState.ACTIVE)
            try:
                return self.rollout_controller.generate_sequences(batch)
            finally:
                if not self.config.rollout_service.debug_run:
                    self.actor_rollout_wg.sleep_worker()
                    self.rollout_controller.update_rollout_state(RolloutState.SLEEP)
        else:
            return self.actor_rollout_wg.generate_sequences(batch)


    def _submit_rollout_async(self, batch: DataProto):
        assert self.config.rollout_service.enable
        print(f'start async generation with metainfo {batch.meta_info}')
        return self.rollout_controller.generate_sequences_async(batch)

    def _wait_rollout_result(self, gen_future):
        print('start wait generation ready')
        self.actor_rollout_wg.wakeup_worker()
        self.rollout_controller.update_rollout_state(RolloutState.ACTIVE)
        result = gen_future.get()
        self.rollout_controller.update_rollout_state(RolloutState.SLEEP)
        self.actor_rollout_wg.sleep_worker()
        return result

    def maybe_finalize_async_save(self, blocking = True):
        if not self.config.actor_rollout_ref.model.use_gptmodel:
            return

        self.actor_rollout_wg.maybe_finalize_async_save(
            self.config.actor_rollout_ref.actor.checkpoint.async_save, 
            blocking
        )
        if self.use_critic:
            self.critic_wg.maybe_finalize_async_save(
                self.config.critic.checkpoint.async_save, 
                blocking
            )


    def _reformat_sample_list(self, batch:DataProto):
        messages = batch.non_tensor_batch[self.config.data.prompt_key].tolist()
        responses = batch.non_tensor_batch['decoded_responses']
        if 'token_level_scores' in batch.batch:
            rewards = batch.batch['token_level_scores'].sum(1)
        elif 'sample_level_scores' in batch.batch:
            rewards = batch.batch['sample_level_scores']
        else:
            raise ValueError(f'batch.batch must contain `token_level_scores` or `sample_level_scores`, got {batch.batch.keys()=}')
        jobs = batch.non_tensor_batch.get('job', [None] * len(messages))

        # in case the data instances do not have the ground truth
        reward_model_configs = batch.non_tensor_batch.get('reward_model',None)
        
        if reward_model_configs is not None:
            answers = [reward_model_config.get("ground_truth","UNK") for reward_model_config in reward_model_configs]
            sample_list = [{'messages': messages[i], "response": responses[i], "ground_truth": answers[i], "reward": rewards[i].item(), "job": jobs[i]} for i in range(len(messages))]
        else:
            sample_list = [{'messages': messages[i], "response": responses[i], "reward": rewards[i].item(), "job": jobs[i]} for i in range(len(messages))]

        for i in range(len(messages)):
            sample_list[i]['prompt_with_chat_template'] = batch.non_tensor_batch['prompt_with_chat_template'][i]
        
        if "saved_info" in batch.non_tensor_batch:
            for i in range(len(messages)):
                sample_list[i].update(batch.non_tensor_batch['saved_info'][i])

        return sample_list

    def _clean_data(self, data_folder, step_dirs, retain_steps):
        # clean checkpoints that are not in retain_steps
        for step, dir_name in step_dirs:
            if step not in retain_steps:
                dir_path = os.path.join(data_folder, dir_name)
                new_dir_name = f"deleting.{dir_name}"
                new_dir_path = os.path.join(data_folder, new_dir_name)
                os.rename(dir_path, new_dir_path)
                try:
                    shutil.rmtree(new_dir_path)
                    print(f"clean {dir_path} successfully")
                except Exception as e:
                    print(f"ignore: clean {dir_path} failed, error: {str(e)}")

    def _retain_checkpoint_by_intervals(self):
        self._retain_by_test_intervals(self.config.trainer.default_local_dir, 'checkpoint')

    def _retain_select_expert_by_intervals(self):
        self._retain_by_test_intervals(self.config.actor_rollout_ref.rollout.select_expert_save_dir, 'select_expert')

    def _retain_by_test_intervals(self, data_folder, name):
        if not self.config.trainer.get('auto_clean_ckpt', False):
            print(f"ignore clean {name} dir when {self.config.trainer.get('auto_clean_ckpt', False)=}")
            return
        test_freq = self.config.trainer.test_freq
        save_freq = self.config.trainer.save_freq
        if test_freq <= 1 or save_freq < 1 or test_freq % save_freq != 0:
            print(f"ignore clean {name} dir when {test_freq=}, {save_freq=}")
            return

        pattern = re.compile(r"global_step_(\d+)")
        step_dirs = []

        for dir_name in os.listdir(data_folder):
            match = pattern.match(dir_name)
            if match and os.path.isdir(os.path.join(data_folder, dir_name)):
                try:
                    step = int(match.group(1))
                    step_dirs.append((step, dir_name))
                except ValueError:
                    continue

        if not step_dirs or len(step_dirs) == 1:
            print(f"ignore clean {name} dir when {step_dirs=}")
            return

        step_dirs.sort(key=lambda x: x[0])
        retain_steps = set()

        # 1. retain the last checkpoint
        last_step = None
        tracker_file = get_checkpoint_tracker_filename(self.config.trainer.default_local_dir)
        if os.path.exists(tracker_file):
            with open(tracker_file, "rb") as f:
                last_step = int(f.read().decode())

        if last_step:
            retain_steps.add(int(last_step))
        else:
            print(f"ignore clean {name} dir when not get value from latest_checkpointed_iteration.txt")
            return

        # 2. retain data by intervals
        for step, dir_name in step_dirs:
            if step % test_freq == 0:
                retain_steps.add(step)

        retain_steps.add(self.global_steps)

        # 3. retain data under asynchronous saving (if applicable)
        self._wait_clean_global_step_data_finished(name)
        # clean ckpt that are not in retain_steps
        clean_data_thread = threading.Thread(
            target=self._clean_data,
            args=(data_folder, step_dirs, retain_steps),
            daemon=True
        )
        self.clean_global_step_data_thread[name] = clean_data_thread
        clean_data_thread.start()

    def _wait_clean_global_step_data_finished(self, thread_name: Optional[str] = None) -> None:
        """
        Wait for cleanup threads to finish (with 60s timeout).
        
        Args:
            thread_name: If given, wait only for this thread; otherwise wait for all.
        """
        threads_to_wait = (
            [(thread_name, self.clean_global_step_data_thread.get(thread_name, None))]
            if thread_name
            else list(self.clean_global_step_data_thread.items())
        )

        for name, thread in threads_to_wait:
            if thread:
                thread.join(timeout=60)
                if thread.is_alive():
                    print(f"Warning: clean {thread_name} is not finished within 60s, pelease delete the {thread_name} manually.")

    def _save_query_samples(self, split = "train", is_first_save=True):
        local_path = os.path.join(self.config.trainer.default_local_dir, '{}_query_samples'.format(split))
        hdfs_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(
            self.config.trainer.default_hdfs_dir, '{}_query_samples'.format(split))

        print(f'Saving query samples to {local_path}')
        os.makedirs(local_path, exist_ok=True)
        if split == 'train' or (split == 'val' and is_first_save):
            mode = 'w'
        elif split == 'val':
            mode = 'a'
        else:
            raise ValueError(f'unrecognized {split=}, expected `train` or `val`')
        with open(os.path.join(local_path,f'global_step_{self.global_steps}.jsonl'), mode, encoding='utf-8') as f:
            if split == 'train':
                query_sample_list_pool = self.train_query_sample_list_pool[:128]
            elif split == "val":
                query_sample_list_pool = self.val_query_sample_list_pool
            else:
                raise NotImplementedError
            for line in query_sample_list_pool:
                f.write(json.dumps(line, ensure_ascii=False) + '\n')

        if hdfs_path is not None:
            print(f'Uploading actor checkpoint to {hdfs_path}')
            hdfs_io.makedirs(hdfs_path, exist_ok=True)
            hdfs_io.copy(src=local_path, dst=hdfs_path)

    def save_entropy_checkpoint(self, local_path):
        entropy_checkpoint = {
            'adaptive_begin': self.adaptive_begin,
            'log_ent_coef': self.log_ent_coef.clone(),
            'entropy_coef_bias': self.entropy_coef_bias,
            'ent_coef_optimizer_state_dict': self.ent_coef_optimizer.state_dict(),
        }
        os.makedirs(local_path, exist_ok=True)
        checkpoint_path = os.path.join(local_path, f'entropy_checkpoint.pt')
        torch.save(entropy_checkpoint, checkpoint_path)
        print(f"Entropy checkpoint saved at: {checkpoint_path}")

    def _save_checkpoint(self, epoch, batches_consumed):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir,
                                                f'global_step_{self.global_steps}')

        entropy_local_path = os.path.join(local_global_step_folder, 'entropy')
        self.save_entropy_checkpoint(local_path=entropy_local_path)

        # save dataloader
        dataloader_local_path = os.path.join(local_global_step_folder, 'data.pt')
        import dill
        # The `DataLoader` object does not track the number of batches consumed in current epoch,
        # so we need to manually update it and use it as a flag to skip the batches that have been consumed
        # when resuming from a checkpoint
        self.train_dataloader.batches_consumed = batches_consumed
        self.train_dataloader.epochs_consumed = epoch
        torch.save(self.train_dataloader, dataloader_local_path, pickle_module=dill)

        # save partial rollout buffer
        if self.config.actor_rollout_ref.rollout.partial_rollout.enable:
            pr_controller_path = os.path.join(local_global_step_folder, 'pr_controller.pt')
            self.pr_controller.save_checkpoint(pr_controller_path)

        # NOTE(baodong.lh): actor_rollout_wg.save_checkpoint and critic_wg.save_checkpoint could become asynchrounous.
        # However, latest_checkpointed_iteration.txt must be served as an atomic flag to help distinguish checkpoints,
        # so it must be defined as a finalized fn inside actor_rollout_wg.save_checkpoint or critic_wg.save_checkpoint.
        # Therefore, PLEASE place synchronous saving code before them.
        if self.use_critic:
            actor_rollout_do_finalize = False
            critic_do_finalize = True
        else:
            actor_rollout_do_finalize = True
            critic_do_finalize = False

        if self.global_steps > self.config.trainer.critic_warmup:
            print(f'local_global_step_folder: {local_global_step_folder}')
            actor_local_path = os.path.join(local_global_step_folder, 'actor')

            actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(
                self.config.trainer.default_hdfs_dir, f'global_step_{self.global_steps}', 'actor')
            self.actor_rollout_wg.save_checkpoint(actor_local_path,
                                                  actor_remote_path,
                                                  self.global_steps,
                                                  remove_previous_ckpt=self.config.trainer.remove_previous_ckpt_in_save,
                                                  do_finalize=actor_rollout_do_finalize)
        else:
            print(f"skip save checkpoint for actor when {self.global_steps=} <= {self.config.trainer.critic_warmup=}")

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, 'critic')
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(
                self.config.trainer.default_hdfs_dir, f'global_step_{self.global_steps}', 'critic')
            self.critic_wg.save_checkpoint(critic_local_path,
                                           critic_remote_path,
                                           self.global_steps,
                                           remove_previous_ckpt=self.config.trainer.remove_previous_ckpt_in_save,
                                           do_finalize=critic_do_finalize)

        
    def load_entropy_checkpoint(self, checkpoint_dir):
        if not os.path.exists(checkpoint_dir):
            print(f"Entropy checkpoint not found: {checkpoint_dir}")
            return
        checkpoint_path = os.path.join(checkpoint_dir, 'entropy_checkpoint.pt')
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        self.log_ent_coef.data = checkpoint['log_ent_coef'].to('cpu')
        self.adaptive_begin = checkpoint['adaptive_begin']
        self.entropy_coef_bias = checkpoint['entropy_coef_bias']
        self.ent_coef_optimizer.load_state_dict(checkpoint['ent_coef_optimizer_state_dict'])
        print(f"Entropy checkpoint loaded from ent_coef:{torch.exp(self.log_ent_coef) - self.entropy_coef_bias}")

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == 'disable':
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError('load from hdfs is not implemented yet')
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == 'auto':
            if global_step_folder is None:
                print('Training from scratch')
                return 0
        else:
            if not (self.config.trainer.resume_from_path and global_step_folder is not None):
                assert isinstance(self.config.trainer.resume_mode, str), "resume ckpt must be str type"
                assert 'global_step_' in self.config.trainer.resume_mode, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_mode
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f'Load from checkpoint folder: {global_step_folder}')
        # set global step
        self.global_steps = int(global_step_folder.split('global_step_')[-1])

        print(f'Setting global step to {self.global_steps}')
        print(f'Resuming from {global_step_folder}')

        actor_path = os.path.join(global_step_folder, 'actor')
        critic_path = os.path.join(global_step_folder, 'critic')
        entropy_path = os.path.join(global_step_folder, 'entropy')
        # load actor
        if self.global_steps > self.config.trainer.critic_warmup:
            self.actor_rollout_wg.load_checkpoint(actor_path,
                                                  del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        else:
            print(f"skip load checkpoint for actor when {self.global_steps=} <= {self.config.trainer.critic_warmup=}")

        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path,
                                           del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        if self.config.trainer.entropy_resume:
            self.load_entropy_checkpoint(entropy_path)

        # load partial rollout manager
        pr_controller_path = os.path.join(global_step_folder, 'pr_controller.pt')
        if self.config.actor_rollout_ref.rollout.partial_rollout.enable and \
            os.path.exists(pr_controller_path):
            self.pr_controller.load_checkpoint(pr_controller_path)

        # load dataloader,
        # TODO: from remote not implemented yet
        old_data_json_files = self.train_dataloader.dataset.jsonl_files
        dataloader_local_path = os.path.join(global_step_folder, 'data.pt')

        if os.path.exists(dataloader_local_path) == False:
            return 0

        self.train_dataloader = torch.load(dataloader_local_path, weights_only=False)
        if self.config.trainer.replace_train_data:
            self.train_dataloader.dataset.jsonl_files = old_data_json_files
            print(f"Replace with json_files: {self.train_dataloader.dataset.jsonl_files}")
        if isinstance(self.train_dataloader.dataset, RLHFDataset):
            self.train_dataloader.dataset.resume_dataset_state()

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix='global_seqlen'):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch['attention_mask']
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch['attention_mask'].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst,
                                                              k_partitions=world_size,
                                                              equal_size=True)
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(seqlen_list=global_seqlen_lst,
                                                    partitions=global_partition_lst,
                                                    prefix=logging_prefix)
        metrics.update(global_balance_stats)

    def _save_stage_data(self, batch: DataProto, stage, epoch, batches_consumed):
        if not self.use_stage_resume:
            return
        
        if "multi_modal_inputs" in batch.non_tensor_batch:
            print(f"WARNING: save_stage_data is not supported in multi-modal training. We enable this for debugging only.")

        local_folder = os.path.join(self.config.trainer.default_local_dir, 'data')
        data_local_path = os.path.join(local_folder, f'{stage}_{epoch}_{batches_consumed}.pt')
        Path(data_local_path).parent.mkdir(parents=True, exist_ok=True)

        torch.save(batch, data_local_path, pickle_protocol=4)
        meta_local_path = os.path.join(local_folder, f'stage_{epoch}_{batches_consumed}.txt')
        with open(meta_local_path, 'w', encoding='utf-8') as f:
            f.write(f'{stage}')

        # save rollout manager for partial rollout
        if self.config.actor_rollout_ref.rollout.partial_rollout.enable:
            pr_controller_path = os.path.join(local_folder, f'{stage}_{epoch}_{batches_consumed}_pr_controller.pt')
            self.pr_controller.save_checkpoint(pr_controller_path)
        print(f"save stage data to {data_local_path}", flush=True)

    def _load_resume_meta(self, local_folder, epoch, batches_consumed):
        meta_local_path = os.path.join(local_folder, f'stage_{epoch}_{batches_consumed}.txt')
        if os.path.exists(meta_local_path):
            with open(meta_local_path, "r", encoding='utf-8') as f:
                stage = f.readline()
            if stage:
                return stage.strip()
        return None

    def _load_config_for_resume_stage(self):
        self.enable_resume_generation = False
        self.enable_resume_adv = False
        use_stage_resume_str = self.config.trainer.use_stage_resume
        if use_stage_resume_str:
            try:
                use_stage_resume_str = use_stage_resume_str.strip().lower()
                if use_stage_resume_str == 'generation':
                    self.enable_resume_generation = True
                elif use_stage_resume_str == 'adv':
                    self.enable_resume_generation = True
                    self.enable_resume_adv = True
                else:
                    raise ValueError(f"support config for resume stage: generation or adv, but got {use_stage_resume_str}")
            except Exception as e:
                raise ValueError(f"support config for resume stage: generation or adv, but got {use_stage_resume_str}")
        self.use_stage_resume = self.enable_resume_generation or self.enable_resume_adv
        print(f"resume stage config, use_stage_resume_str:{self.config.trainer.use_stage_resume}," \
              f" enable_resume_generation:{self.enable_resume_generation}, enable_resume_adv:{self.enable_resume_adv}," \
              f" use_stage_resume:{self.use_stage_resume}", flush=True)

    def _resume_stage_data(self, epoch, batches_consumed):
        if not self.use_stage_resume or self._stage_resume_done:
            return None, None
        checkpoint_folder = self.config.trainer.default_local_dir
        if not os.path.isabs(checkpoint_folder):
            working_dir = os.getcwd()
            checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
        local_folder = os.path.join(checkpoint_folder, 'data')
        stage = self._load_resume_meta(local_folder, epoch, batches_consumed)
        outputs = None
        if stage:
            if stage == 'adv' and not self.enable_resume_adv:
                stage = 'generation'
            data_local_path = os.path.join(local_folder, f'{stage}_{epoch}_{batches_consumed}.pt')
            if os.path.exists(data_local_path):
                print(f"resume data from {data_local_path}", flush=True)
                outputs = torch.load(data_local_path, weights_only=False)
            else:
                print(f"resume data from {data_local_path}, but not found", flush=True)
            # load partial rollout manager
            pr_controller_path = os.path.join(local_folder, f'{stage}_{epoch}_{batches_consumed}_pr_controller.pt')
            if self.config.actor_rollout_ref.rollout.partial_rollout.enable:
                if os.path.exists(pr_controller_path):
                    self.pr_controller.load_checkpoint(pr_controller_path)
                else:
                    outputs = None
                    print(f"resume partial rollout buffer from {pr_controller_path}, but not found", flush=True)
        self._stage_resume_done = True
        return stage, outputs

    def _delete_file_by_pattern(self, local_folder, pattern, keep_latest_stage_data_num):
        files = []
        for filename in os.listdir(local_folder):
            match = pattern.match(filename)
            if match:
                filepath = os.path.join(local_folder, filename)
                if not os.path.isfile(filepath):
                    continue
                mtime = os.path.getmtime(filepath)
                files.append((mtime, filepath))

        if len(files) > keep_latest_stage_data_num:
            files.sort(reverse=True, key=lambda x: x[0])
            to_delete = files[keep_latest_stage_data_num:]

            for _, filepath in to_delete:
                try:
                    os.remove(filepath)
                    print(f"delete {filepath} to keep the number of latest stage data <= {keep_latest_stage_data_num}", flush=True)
                except Exception as e:
                    print(f"delete {filepath} for stage data failed, ignore", flush=True)

    def _keep_latest_stage_data(self, stage_name_list, keep_latest_stage_data_num):
        if not self.use_stage_resume or keep_latest_stage_data_num <= 0:
            return
        checkpoint_folder = self.config.trainer.default_local_dir
        if not os.path.isabs(checkpoint_folder):
            working_dir = os.getcwd()
            checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
        local_folder = os.path.join(checkpoint_folder, 'data')
        # data file
        for stage_name in stage_name_list:
            escaped_name = re.escape(stage_name)
            pattern = re.compile(rf'^{escaped_name}_(\d+)_(\d+)\.pt$')
            self._delete_file_by_pattern(local_folder, pattern, keep_latest_stage_data_num)
        # meta file
        escaped_name = re.escape("stage")
        pattern_meta = re.compile(rf'^{escaped_name}_(\d+)_(\d+)\.txt$')
        self._delete_file_by_pattern(local_folder, pattern_meta, keep_latest_stage_data_num)        


    def _process_reward(self, batch, metrics, reward_tensor, task_list, overlength_reward_tensor, jobs, decoded_responses, is_test=False):
        batch.non_tensor_batch['job'] = jobs
        batch.non_tensor_batch['decoded_responses'] = decoded_responses
        if self.reward_fn.enable_overlength_reward:
            coef = self.reward_fn.overlength_reward_coef
            batch.batch['overlength_rewards'] = overlength_reward_tensor
            batch.batch['token_level_scores'] = reward_tensor + coef * overlength_reward_tensor
        else:
            batch.batch['token_level_scores'] = reward_tensor

        if self.config.algorithm.get('enable_zh_token_ids_penalty', False):
            coef = self.config.algorithm.get('zh_token_ids_penalty_coef', 1.0)

            use_unieval_token_penalty = any([job.get("codeswitch_token_penalty", None) is not None for job in jobs])

            if not use_unieval_token_penalty:
                # use zh token penalty
                response_ids = batch.batch['responses']
                penalty_mask = torch.isin(response_ids, self.zh_token_ids_tensor)
                # 注意这里的penalty_scores是负值
                penalty_scores = penalty_mask.to(torch.float32).neg()

                # 开启全局zh惩罚后，从add_zh_token_ids_penalty字段进一步读取是否需要惩罚
                add_zh_token_ids_penalty = torch.tensor([job.get('add_zh_token_ids_penalty', False) for job in jobs], dtype=torch.float32)
                penalty_scores = penalty_scores * add_zh_token_ids_penalty.unsqueeze(1)
                if add_zh_token_ids_penalty.sum() == 0:
                    print('!!!Warning!!! You have enabled zh_token_ids_penalty, but no job has add_zh_token_ids_penalty = True. Please check your data files!!!')

            else:
                # use unieval token penalty
                response_ids = batch.batch['responses']
                response_length = response_ids.shape[1]

                penalty_scores = []
                for job in jobs:
                    codeswitch_token_penalty = deepcopy(job.get("codeswitch_token_penalty", []))
                    if len(codeswitch_token_penalty) <= response_length:
                        codeswitch_token_penalty += [0] * (response_length - len(codeswitch_token_penalty))
                    else:
                        print(f'!!!Warning!!! codeswitch_token_penalty is too long for response length ({len(codeswitch_token_penalty)}>{response_length})!!!')
                        codeswitch_token_penalty = [0] * response_length
                    penalty_scores.append(codeswitch_token_penalty)

                penalty_scores = -torch.tensor(penalty_scores, device=response_ids.device, dtype=torch.float32)

            # zcj: 如果未来需要加更多penalty，可以分别记录，再汇总到token_level_penalties字段
            batch.batch['token_level_penalties'] = penalty_scores * coef

        compute_metrics_for_jobs(jobs, metrics, task_list, reward_tensor)

        is_correct_tensor = []
        for i in range(len(task_list)):
            is_correct_tensor.append(jobs[i]['is_correct'])
        batch.batch['is_correct'] = torch.tensor(is_correct_tensor, dtype=torch.float32)
        is_correct_tensor = batch.batch['is_correct'].numpy()

        if is_test:
            return batch

        sequence_level_reward_tensor = []
        for i in range(len(task_list)):
            sequence_level_reward_tensor.append(jobs[i]['reward'])
        sequence_level_reward_tensor = torch.tensor(sequence_level_reward_tensor, dtype=torch.float32)

        # Group rewards by uid
        uids = batch.non_tensor_batch['uid']
        unique_uids = np.unique(uids)
        uid2accs = {}
        valid_mask = torch.ones(len(uids), dtype=torch.bool)
        solve_none = 0
        solve_all = 0
        for uid in unique_uids:
            uid_mask = uids == uid
            uid_accuracies = is_correct_tensor[uid_mask]

            # Check if all rewards are 0 or all are 1 for this uid
            if np.all(uid_accuracies == 0.):
                valid_mask[uid_mask] = False
                solve_none += 1
            elif np.all(uid_accuracies == 1):
                valid_mask[uid_mask] = False
                solve_all += 1

            uid2accs[uid] = uid_accuracies.mean()

        # Log to metrics
        metrics['batch/solve_none'] = solve_none / len(unique_uids)
        metrics['batch/solve_all'] = solve_all / len(unique_uids)
        metrics['batch/solve_partial'] = 1 - metrics['batch/solve_none'] - metrics['batch/solve_all']

        # Log solve_all/none by task
        tasks = batch.non_tensor_batch["task"]
        unique_tasks = np.unique(tasks)
        for task in unique_tasks:
            task_mask = (tasks == task)
            solve_none = 0
            solve_all = 0
            solve_partial = 0
            for uid in unique_uids:
                uid_mask = uids == uid
                uid_accuracies = is_correct_tensor[uid_mask & task_mask]

                # Check if all rewards are 0 or all are 1 for this uid
                if len(uid_accuracies) == 0:
                    continue
                if np.all(uid_accuracies == 0.):
                    solve_none += 1
                elif np.all(uid_accuracies == 1):
                    solve_all += 1
                else:
                    solve_partial += 1

            # Log to metrics
            if solve_all + solve_none + solve_partial > 0:
                metrics[f'batch/{task}/solve_none'] = solve_none / (solve_all + solve_none + solve_partial)
                metrics[f'batch/{task}/solve_all'] = solve_all / (solve_all + solve_none + solve_partial)
                metrics[f'batch/{task}/solve_partial'] = 1 - metrics[f'batch/{task}/solve_none'] - metrics[f'batch/{task}/solve_all']

        if self.config.algorithm.enable_group_filter:
            if self.config.reward_model.get('compute_async', False):
                print("Warning: group_filter is enabled, but reward model compute_async is enabled. \
                    This will cause first_minibatch_pg_clipfrac non-zero")

            good_uids = []
            for uid in unique_uids:
                uid_mask = uids == uid
                uid_accuracies = is_correct_tensor[uid_mask]
                uid_rewards = sequence_level_reward_tensor[uid_mask] # only to calculate group filter

                
                if self.config.algorithm.keep_easy:
                    if any(elem > 0 for elem in  uid_rewards.detach().tolist()):
                        good_uids.append(uid)
                else:
                    if len(set(uid_rewards.detach().tolist())) > 1:
                        good_uids.append(uid)

            train_bs = self.config.data.train_batch_size

            uid_accs = list(uid2accs.items())

            if len(good_uids) > 0:
                print(f"Dynamic Sampling {len(good_uids)=}, needed {train_bs=}")
                if len(good_uids) >= train_bs:
                    selected_uids = good_uids[:train_bs]
                else:
                    selected_uids = good_uids[:]
                    while len(selected_uids) < train_bs:
                        selected_uids = selected_uids + selected_uids
                    selected_uids = selected_uids[:train_bs]
            else:
                selected_uids = [uid for uid, acc in uid_accs][:train_bs]
                print(f"Dynamic Sampling no good_uids, {len(uid_accs)=} {train_bs=}")
            selected_indices = []
            for uid in selected_uids:
                selected_indices += list(np.where(uids == uid)[0])

            batch = batch.index_select(selected_indices)
            print(f'[group_filter] selected {len(good_uids)}/{len(unique_uids)} uids, {len(selected_indices)}/{len(batch)} samples')

        # compute rewards. apply_kl_penalty if available
        if not self.config.actor_rollout_ref.actor.get('use_kl_loss', False):
            batch, kl_metrics = apply_kl_penalty(batch,
                                                    kl_ctrl=self.kl_ctrl,
                                                    kl_penalty=self.config.algorithm.kl_penalty)
            metrics.update(kl_metrics)
        else:
            batch.batch['token_level_rewards'] = batch.batch['token_level_scores']

        # need return here because enable_group_filter logic re-assign batch
        return batch

    def _gen_dummy_batch(self, gen_batch):
        from tensordict import TensorDict
        batch = gen_batch.batch
        batch_size, prompt_length = batch["input_ids"].shape
        response_length = self.config.data.max_response_length
        responses = torch.randint(0, 151644, size=(batch_size, response_length), dtype=torch.int64)

        prompt_idx = batch["input_ids"]
        response_idx = responses
        input_ids = torch.cat([prompt_idx, response_idx], dim=1)

        prompt_mask = batch["attention_mask"]
        response_mask = torch.ones((batch_size, response_length), dtype=torch.int64)
        attention_mask = torch.cat([prompt_mask, response_mask], dim=1)

        prompt_position = batch["position_ids"]
        response_position = torch.arange(prompt_length, prompt_length + response_length, dtype=torch.int64).repeat(batch_size, 1)
        position_ids = torch.cat([prompt_position, response_position], dim=1)

        dummy_batch = TensorDict(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "prompts": batch["input_ids"],
                "responses": responses,
            },
            batch_size=batch_size,
            device='cpu',
        )
        return DataProto(batch=dummy_batch)

    def _add_task_wise_keys_to_batch(self, batch):
        # Add tasks to batch
        tasks = batch.non_tensor_batch["task"]
        attention_mask = batch.batch["attention_mask"]
        assert len(tasks) == len(attention_mask)
        tasks = np.array([task.split("/")[0] for task in tasks])  # high-level tasks
        unique_tasks = sorted(list(np.unique(tasks)))
        task_dict = {}
        count = 0
        for task in unique_tasks:
            task_dict[task] = count
            count += 1
        tensor_tasks = torch.tensor([task_dict[task] for task in tasks]).unsqueeze(1)
        batch.batch["task"] = tensor_tasks
        batch.non_tensor_batch["raw_unique_tasks"] = to_numpy_object_array(
            [unique_tasks for _ in range(len(batch.batch))]
        )

        batch.non_tensor_batch["unique_tasks"] = to_numpy_object_array(
            [[task_dict[task] for task in unique_tasks] for _ in range(len(batch.batch))]
        )

    def _get_next_batch(self, epoch, global_steps):
        if self._train_data_iter is None:
            # We manually set the seed for the sampler to ensure the same order of data in each epoch
            if getattr(self.train_dataloader.sampler, "generator", None) is not None:
                self.train_dataloader.sampler.generator.manual_seed(epoch)
            self._train_data_iter = iter(self.train_dataloader)
        try:
            batch_dict = next(self._train_data_iter)
        except StopIteration:
            # We manually set the seed for the sampler to ensure the same order of data in each epoch
            if getattr(self.train_dataloader.sampler, "generator", None) is not None:
                self.train_dataloader.sampler.generator.manual_seed(epoch + 1)
            self._train_data_iter = iter(self.train_dataloader)
            batch_dict = next(self._train_data_iter)

        batch = DataProto.from_single_dict(batch_dict)
        max_gen_length = 0
        for job in batch.non_tensor_batch['job']:
            sample_max_gen_length = job.get("max_gen_length", None)
            if sample_max_gen_length:
                max_gen_length = max(max_gen_length, sample_max_gen_length)
            else:
                max_gen_length = 0
                print("some samples does not has max_gen_length, use default generate length")
                break
        batch.meta_info['max_gen_length'] = max_gen_length
        batch.non_tensor_batch['uid'] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))],
                                                 dtype=object)

        return batch
        

    def _prepare_for_generation(self, batch, global_steps):
        # use random scaffold for agent tasks
        if self.config.actor_rollout_ref.rollout.get("random_scaffold_rate",0) > 0 and "extra_info" in batch.non_tensor_batch:
            for extra_info in batch.non_tensor_batch["extra_info"]:
                scaffold_candidates = extra_info.get("scaffold_candidates", ["openhands", "sweagent", "qwencode"])
                scaffold = extra_info.get("scaffold","openhands")
                if random.random() < self.config.actor_rollout_ref.rollout.get("random_scaffold_rate",0):
                    scaffold = random.choice(scaffold_candidates)
                extra_info["scaffold"] = scaffold

        batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.over_sampling.n, interleave=False)
        batch.non_tensor_batch['traj_uid'] = np.array([str(i) for i in range(len(batch.batch))],
                                                      dtype=object)
        traj2idx = {traj_uid: idx for idx, traj_uid in enumerate(batch.non_tensor_batch['traj_uid'])}
        # pop those keys for generation
        if self.config.data.lazy_process_data:
            gen_batch = batch
        else:
            gen_batch = batch.pop(
                batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                non_tensor_batch_keys=['messages', 'job', 'data_source', 'extra_info', 'traj_uid', 'uid'],
            )
        gen_batch.meta_info['global_step'] = global_steps
        return batch, gen_batch, traj2idx

    def _postprocess_rollout_result(self, epoch, batches_consumed, batch, gen_batch, traj2idx, gen_batch_output, metrics, timing_raw):
        turn_counts = [get_generation_turn_count(job) for job in gen_batch_output.non_tensor_batch['job']]
        metrics["batch/avg_turn_count"] = np.mean(turn_counts)
        metrics["batch/max_turn_count"] = np.max(turn_counts)
        metrics["batch/min_turn_count"] = np.min(turn_counts)

        have_tool_calls = [get_have_tool_call(job) for job in gen_batch_output.non_tensor_batch['job']]
        metrics["batch/avg_have_tool_call"] = np.mean(have_tool_calls)

        metrics.update(compute_agent_metrics(gen_batch_output.meta_info.pop("metrics", {})))
        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
            assert not self.use_over_sampling, 'REMAX does not support over-sampling'
            with _timer('gen_max', timing_raw):
                gen_baseline_batch = deepcopy(gen_batch)
                gen_baseline_batch.meta_info['do_sample'] = False
                gen_baseline_output = self._submit_actor_rollout(gen_baseline_batch)

                batch = batch.union(gen_baseline_output)
                reward_baseline_tensor, _ = self.reward_fn(batch, is_test=False)
                reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                batch.batch['reward_baselines'] = reward_baseline_tensor

                del gen_baseline_batch, gen_baseline_output
        
        enable_traj_slice = gen_batch_output.meta_info.get("enable_traj_slice", False)
        if enable_traj_slice:
            # pad to a multiple of len(batch)
            gen_batch_output, _ = pad_dataproto_to_divisor(gen_batch_output, len(batch))
            gen_batch_output.meta_info["expand_ratio"] = len(gen_batch_output) // len(batch)

        if self.use_over_sampling or enable_traj_slice:
            indices = [traj2idx[x] for x in gen_batch_output.non_tensor_batch['traj_uid']]
            batch = batch.index_select(indices)

        batch = batch.union(gen_batch_output)
        self._save_stage_data(batch, "generation", epoch, batches_consumed)
        return batch

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from verl.utils.tracking import Tracking
        from omegaconf import OmegaConf

        logger = Tracking(project_name=self.config.trainer.project_name,
                          experiment_name=self.config.trainer.experiment_name,
                          default_backend=self.config.trainer.logger,
                          config=OmegaConf.to_container(self.config, resolve=True))

        self.global_steps = 0
        self.epoch = 0

        # load checkpoint before doing anything
        self._load_checkpoint()
        self.val_data_iter = iter(self.val_dataloader)
        self.next_val_batch_info = None
        self.next_batch_info = None

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get('val_before_train', True):
            if self.config.offline_eval.get("enable", False):
                from verl.utils.offline_eval import submit_offline_eval_dlc_job
                submit_offline_eval_dlc_job(self.config, self.global_steps, self.dlc_job_id, logger, "val_before_train")
            else:
                val_metrics = self._validate()
                pprint(f'Initial validation metrics: {val_metrics}')
                logger.log(data=val_metrics, step=self.global_steps)
                if self.config.trainer.get('val_only', False):
                    return

        self.use_over_sampling = self.config.actor_rollout_ref.rollout.over_sampling.n > self.config.actor_rollout_ref.rollout.n
        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self._train_data_iter = None

        batches_consumed_of_last_ckpt_in_current_epoch = getattr(self.train_dataloader, 'batches_consumed', 0)
        epochs_consumed = getattr(self.train_dataloader, 'epochs_consumed', 0)
        if batches_consumed_of_last_ckpt_in_current_epoch == len(self.train_dataloader):
            batches_consumed_of_last_ckpt_in_current_epoch = 0
            epochs_consumed += 1

        if self.config.trainer.enable_overlap_next_rollout:
            self.rollout_controller.update_rollout_state(RolloutState.SLEEP)

        for epoch in range(epochs_consumed, self.config.trainer.total_epochs):
            self.epoch = epoch
            batches_consumed = 0

            for batch_idx in range(len(self.train_dataloader)):
                # if we resume from a checkpoint, we need to skip the batches that have been consumed
                if batches_consumed < batches_consumed_of_last_ckpt_in_current_epoch:
                    self._get_next_batch(epoch, self.global_steps)
                    batches_consumed += 1
                    continue
                
                # Reset the flag for the next epoch to avoid skipping batches again
                batches_consumed_of_last_ckpt_in_current_epoch = 0

                print('=' * 20, f'Epoch {epoch}, consumed {batches_consumed} batches, Step {self.global_steps}', '=' * 20)
                metrics = {}
                timing_raw = {}

                is_last_step = self.global_steps >= self.total_training_steps
                with _timer('step', timing_raw):
                    stage, resume_batch = self._resume_stage_data(epoch, batches_consumed)
                    if self.next_batch_info is not None:
                        batch, gen_batch, traj2idx, gen_batch_output_future = self.next_batch_info
                        print('start generation')
                        with _timer('gen', timing_raw):
                            gen_batch_output = self._wait_rollout_result(gen_batch_output_future)
                        batch = self._postprocess_rollout_result(
                            epoch, batches_consumed,
                            batch, gen_batch, traj2idx,
                            gen_batch_output, metrics, timing_raw)
                        self.next_batch_info = None
                    elif resume_batch and stage in ['generation', 'adv'] and 'multi_modal_inputs' not in resume_batch.non_tensor_batch:
                        batch = self._get_next_batch(epoch, self.global_steps)
                        print(f'resume stage batch for generation, epoch:{epoch}, batches_consumed:{batches_consumed}', flush=True)
                        batch = resume_batch
                    elif self.config.actor_rollout_ref.rollout.partial_rollout.enable:
                        assert not self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX, "partial_rollout does not support REMAX advantage estimator yet"
                        batch = self._get_next_batch(epoch, self.global_steps)
                        # repeat to align with repeated responses in rollout
                        batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=False)
                        # generate a batch
                        print('start generation')
                        with _timer('gen', timing_raw):
                            if self.config.actor_rollout_ref.actor_debug_mode:
                                batch = self._gen_dummy_batch(batch)
                            else:
                                batch, pr_info = self.pr_controller.generate_sequences(self.global_steps, batch)
                                metrics.update(compute_pr_metrics(pr_info))
                                if len(batch) == 0:
                                    continue
                        self._save_stage_data(batch, "generation", epoch, batches_consumed)
                    else:
                        batch = self._get_next_batch(epoch, self.global_steps)
                        batch, gen_batch, traj2idx = self._prepare_for_generation(batch, self.global_steps)
                        print('start generation')
                        with _timer('gen', timing_raw):
                            if self.config.actor_rollout_ref.actor_debug_mode:
                                gen_batch_output = self._gen_dummy_batch(gen_batch)
                            else:
                                gen_batch_output = self._submit_actor_rollout(gen_batch)
                        batch = self._postprocess_rollout_result(
                            epoch, batches_consumed,
                            batch, gen_batch, traj2idx,
                            gen_batch_output, metrics, timing_raw)

                        print_memory_info(f"before del gen_batch_output")
                        del gen_batch_output
                        del gen_batch
                        del traj2idx
                        gc.collect()
                        print_memory_info(f"after del gen_batch_output")

                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)
                    # compute global_valid tokens
                    batch.meta_info['global_token_num'] = torch.sum(batch.batch['attention_mask'], dim=-1).tolist()
                    batch.meta_info['global_step'] = self.global_steps

                    if resume_batch and stage in ['adv'] and self.enable_resume_adv:
                        print(f'resume stage batch for adv, epoch:{epoch}, batches_consumed:{batches_consumed}', flush=True)
                        batch = resume_batch
                    else:
                        # compute rewards
                        print('start compute reward')
                        with _timer('reward', timing_raw):
                            # compute scores. Support both model and function-based.
                            # We first compute the scores using reward model. Then, we call reward_fn to combine
                            # the results from reward model and rule-based results.
                            if self.use_rm:
                                # we first compute reward model score
                                reward_tensor = self.rm_wg.compute_rm_score(batch)
                                batch = batch.union(reward_tensor)

                            reward_batch_keys = ['responses', 'prompts', 'attention_mask', 'score', "token_level_penalties"]
                            reward_non_tensor_batch_keys = ['job', 'data_source', 'task']
                            reward_batch = batch.select(batch_keys = reward_batch_keys, non_tensor_batch_keys = reward_non_tensor_batch_keys, strict=False)
                            if self.config.reward_model.get('compute_async', False):
                                future_reward = compute_unieval_reward_async(reward_batch, self.reward_fn, is_test=False)
                            else:
                                # we combine with rule-based rm
                                reward_tensor, task_list, overlength_reward_tensor, jobs, decoded_responses = compute_unieval_reward(reward_batch, self.reward_fn, is_test=False)
                                batch = self._process_reward(batch, metrics, reward_tensor, task_list, overlength_reward_tensor, jobs, decoded_responses)

                        if self.config.actor_rollout_ref.rollout.get('diversity', None) and self.config.actor_rollout_ref.rollout.diversity.get('enable', False):
                            print('start async computing diversity metrices')
                            diversity_batch = batch.select(non_tensor_batch_keys=['uid'])
                            diversity_future = calculate_diversity_async(diversity_batch, self.config.actor_rollout_ref.rollout.diversity.get('timeout_minutes', 5))

                        # recompute old_log_probs
                        print('start compute log prob')
                        batch.meta_info['adv_estimator'] = self.config.algorithm.adv_estimator
                        print(f"Before compute log prob: {batch.meta_info.get('replay_rollout_experts', False)=}")
                        with _timer('old_log_prob', timing_raw):
                            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                            old_log_prob_metrics = old_log_prob.meta_info.get('old_log_prob_metrics', None)
                            if old_log_prob_metrics:
                                old_log_prob_metrics = reduce_metrics(old_log_prob_metrics)
                                metrics.update(old_log_prob_metrics)
                        # reuse rollout log_probs as old_log_probs
                        if self.config.actor_rollout_ref.actor.use_inference_engine_logits:
                            old_log_prob = DataProto.from_dict(tensors={"old_log_probs": batch.batch["rollout_log_probs"]}, 
                            meta_info={"temperature": self.config.actor_rollout_ref.rollout.temperature})
                        batch = batch.union(old_log_prob)

                        if self.use_reference_policy:
                            # compute reference log_prob
                            print('start compute ref log prob')
                            with _timer('ref', timing_raw):
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                ref_log_prob_metrics = ref_log_prob.meta_info.get('ref_log_prob_metrics', None)
                                if ref_log_prob_metrics is not None:
                                    ref_log_prob_metrics = reduce_metrics(ref_log_prob_metrics)
                                    metrics.update(ref_log_prob_metrics)
                                batch = batch.union(ref_log_prob)

                        # compute values
                        if self.use_critic:
                            print('start compute values')
                            with _timer('values', timing_raw):
                                values = self.critic_wg.compute_values(batch)
                                batch = batch.union(values)

                        # compute advantages, executed on the driver process
                        print('start compute adv')
                        with _timer('adv', timing_raw):
                            if self.config.reward_model.get('compute_async', False):
                                reward_tensor, task_list, overlength_reward_tensor, jobs, decoded_responses, time_used = ray.get(future_reward)
                                timing_raw['reward_async'] = time_used
                                batch = self._process_reward(batch, metrics, reward_tensor, task_list, overlength_reward_tensor, jobs, decoded_responses)
                            with _timer('adv_update_meta_info', timing_raw):
                                if self.config.actor_rollout_ref.rollout.partial_rollout.enable:
                                    cache_meta_info = self.pr_controller.update_meta_info(batch)
                                else:
                                    cache_meta_info = None
                            self._add_task_wise_keys_to_batch(batch)
                            batch = compute_advantage(batch,
                                    adv_estimator=self.config.algorithm.adv_estimator,
                                    gamma=self.config.algorithm.gamma,
                                    lam=self.config.algorithm.lam,
                                    num_repeat=self.config.actor_rollout_ref.rollout.n,
                                    divide_by_std=self.config.algorithm.divide_by_std,
                                    length_penalty_coeff_high=self.config.algorithm.length_penalty_coeff_high,
                                    length_penalty_coeff_low=self.config.algorithm.length_penalty_coeff_low,
                                    high_entropy_proportion_hard=self.config.algorithm.high_entropy_proportion_hard,
                                    high_entropy_proportion_easy=self.config.algorithm.high_entropy_proportion_easy,
                                    acc_threshold=self.config.algorithm.acc_threshold,
                                    end_thinking_token_id=self.tokenizer.encode("</think>")[0],
                                    only_thinking_penalty=self.config.algorithm.only_thinking_penalty,
                                    target_negative_ratio=self.config.algorithm.target_negative_ratio,
                                    balance_negative_samples=self.config.algorithm.balance_negative_samples,
                                    use_optimal_reward_baseline=self.config.algorithm.use_optimal_reward_baseline,
                                    normalize_adv=self.config.algorithm.normalize_adv,
                                    meta_info=cache_meta_info)

                        if batch.meta_info is not None and batch.meta_info.get('proportion_over_acc_threshold'):
                            metrics.update({"proportion_over_acc_threshold": batch.meta_info['proportion_over_acc_threshold']})
                        
                        if batch.meta_info is not None and batch.meta_info.get('per_task_stats'):
                            for task, task_stats in batch.meta_info['per_task_stats'].items():
                                for metric_name, metric_value in task_stats.items():
                                    metrics.update({f"batch/{task}/{metric_name}": metric_value})

                        if self.config.actor_rollout_ref.rollout.get('diversity', None) and self.config.actor_rollout_ref.rollout.diversity.get('enable', False):
                            diversity_metrics, execution_time = ray.get(diversity_future)
                            timing_raw['diversity'] = execution_time
                            metrics.update(diversity_metrics)

                        # save querys sampled each step
                        self.train_query_sample_list_pool = self._reformat_sample_list(batch)
                        # batch.non_tensor_batch['decoded_responses'] = np.array([str(sample['response']) for sample in self.train_query_sample_list_pool], dtype=object)
                        self._save_query_samples(split="train")
                        if self.enable_resume_adv:
                            self._save_stage_data(batch, "adv", epoch, batches_consumed)
                        self._keep_latest_stage_data(['generation', 'adv'], self.config.trainer.keep_latest_stage_data_num)

                        print('start computing code-switch metrices')
                        with _timer('compute_code_switch', timing_raw):
                            metrics.update(compute_zh_ratio_metrics(self.train_query_sample_list_pool))
                        print('end computing code-switch metrices')
                    
                    # Finalize t-1 step async save requests. Please note that ckpt save time << rollout time now.
                    # [TODO (baodong.lh): reuse same cpu memory for offloading and (async) save checkpoint]
                    self.maybe_finalize_async_save(blocking=True)

                    # update critic
                    if self.use_critic:
                        with _timer('update_critic', timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info['metrics'])
                        metrics.update(critic_output_metrics)

                    need_validate = (
                        self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and
                        (is_last_step or  self.global_steps % self.config.trainer.test_freq == 0)
                        and not self.config.actor_rollout_ref.actor_debug_mode
                    )
                    if self.config.trainer.enable_overlap_next_rollout and not is_last_step and not need_validate:
                        # overlapping train batch
                        next_batch = self._get_next_batch(epoch, self.global_steps + 1)
                        next_batch, next_gen_batch, next_traj2idx = self._prepare_for_generation(next_batch, self.global_steps + 1)
                        next_gen_batch_output_future = self._submit_rollout_async(next_gen_batch)
                        self.next_batch_info = (next_batch, next_gen_batch, next_traj2idx,
                                                next_gen_batch_output_future)
                    elif self.config.trainer.enable_overlap_next_rollout and need_validate:
                        # overlapping validate batch
                        val_batch, val_gen_batch = self._get_next_val_batch(epoch, self.global_steps)
                        if val_batch is not None:
                            val_gen_output_future = self._submit_rollout_async(val_gen_batch)
                            self.next_val_batch_info = (val_batch, val_gen_batch, val_gen_output_future)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup < self.global_steps:
                        # update actor
                        with _timer('update_actor', timing_raw):
                            if self.adaptive_begin:
                                batch.meta_info['entropy_coef'] = torch.exp(self.log_ent_coef).detach().item() - self.entropy_coef_bias
                            else:
                                batch.meta_info['entropy_coef'] = self.init_entropy_coef
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        if 'multi_modal_inputs' in batch.non_tensor_batch:
                            del batch.non_tensor_batch['multi_modal_inputs']
                        actor_output_metrics = reduce_metrics(actor_output.meta_info['metrics'])
                        metrics.update(actor_output_metrics)

                        if self.adaptive_begin:
                            cur_entropy = actor_output.meta_info['metrics']['actor/entropy_loss']
                            ent_coef_loss = (self.log_ent_coef * (
                                    torch.tensor(cur_entropy) - self.target_entropy).detach()).mean()
                            self.ent_coef_optimizer.zero_grad()
                            ent_coef_loss.backward()
                            self.ent_coef_optimizer.step()
                            entropy_metrics = {'entropy/coef': torch.exp(self.log_ent_coef) - self.entropy_coef_bias,
                                               'entropy/loss': ent_coef_loss.item()}
                        else:
                            entropy_metrics = {'entropy/coef': self.init_entropy_coef,
                                               'entropy/loss': 0.0}
                        # print(f"entropy_metrics:{entropy_metrics}, cur_entropy:{cur_entropy}")
                        metrics.update(entropy_metrics)

                        if self.entropy_control == 'two_stage' and not self.adaptive_begin:
                            cur_entropy = actor_output.meta_info['metrics']['actor/entropy_loss']
                            if cur_entropy >= self.target_entropy:
                                self.adaptive_begin = True
                        
                    # validate
                    if need_validate:
                        if self.config.offline_eval.get("enable", False):
                            from verl.utils.offline_eval import submit_offline_eval_dlc_job
                            submit_offline_eval_dlc_job(self.config, self.global_steps, self.dlc_job_id, logger, "runtime")
                        else:
                            with _timer('testing', timing_raw):
                                val_metrics: dict = self._validate()
                                if is_last_step:
                                    last_val_metrics = val_metrics
                            metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and ( is_last_step or \
                            self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer('save_checkpoint', timing_raw):
                            self._save_checkpoint(epoch=epoch, batches_consumed=batches_consumed+1)
                            self._retain_checkpoint_by_intervals()
                            if self.config.actor_rollout_ref.rollout.enable_return_routed_experts:
                                self._retain_select_expert_by_intervals()
                    if self.config.actor_rollout_ref.rollout.partial_rollout.enable:
                        self.pr_controller.clean_meta_info()
                # collect metrics
                with _timer('compute_metrics', timing_raw):
                    metrics.update(compute_data_metrics(batch=batch, n=self.config.actor_rollout_ref.rollout.n, config=self.config.trainer.metrics, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))

                config = self.config
                n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes
                # Implement actual tflpo and theoretical tflpo
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    if not self.config.offline_eval.get("enable", False):
                        pprint(f'Final validation metrics: {last_val_metrics}')
                    self.maybe_finalize_async_save(blocking = True)
                    self._wait_clean_global_step_data_finished()
                    return

                self.global_steps += 1
                batches_consumed += 1
        self.maybe_finalize_async_save(blocking = True)
        self._wait_clean_global_step_data_finished()
