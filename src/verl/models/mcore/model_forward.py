# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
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

from flash_attn.bert_padding import pad_input, unpad_input

from verl.utils.megatron import sequence_parallel as sp_utils
from verl.utils.megatron.sequence_parallel import PadMode
from verl.utils.megatron import tensor_parallel as tp_utils
from verl.utils.megatron import context_parallel as cp_utils
import torch
import torch.distributed as dist
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core import parallel_state as mpu
from megatron.core.tensor_parallel import gather_from_sequence_parallel_region
from megatron.core.transformer.moe.router_utils import route_capture, routing_replay

from verl.utils.megatron_utils import unwrap_model
from .util import build_packed_seq_params, build_packed_seq_params_with_seq_idx
from verl.utils.torch_functional import create_prompt_token_mask_rmpad


def gptmodel_forward(
    model,
    input_ids,
    attention_mask,
    position_ids,
    sequence_parallel,
    value_model=False,
    pack_seqs=True,
    logits_processor=None,
    past_selected_experts=None,
    output_selected_experts=False,
    **kwargs,
):
    """Default forward pass for GPT models with optional sequence packing."""
    pre_process = unwrap_model(model).pre_process
    post_process = unwrap_model(model).post_process
    is_hybrid_model = kwargs.get('is_hybrid_model', False)
    enable_mtp_loss = kwargs.get('enable_mtp_loss', False)
    
    if enable_mtp_loss: # if forward only, eg. compute old_log_probs, disable mtp loss
        unwrap_model(model).config.use_mtp = True
    else:
        unwrap_model(model).config.use_mtp = False

    if pack_seqs:
        batch_size, seq_len = attention_mask.shape[:2]
        # flatten/unpad
        input_ids_rmpad, indices, cu_seqlens, max_seqlen_in_batch, used_seqlens_in_batch = \
            unpad_input(input_ids.unsqueeze(dim=-1), attention_mask)  # (total_nnz, 1)
        position_ids_rmpad, *_ = unpad_input(position_ids.unsqueeze(dim=-1), attention_mask)  # (total_nnz, 1)
        past_selected_experts_rmpad = sp_utils.unpad_reused_tensor(past_selected_experts, indices)
        past_selected_experts_on_this_tp_rank = sp_utils.get_reused_tensor_on_this_tp_and_cp_rank(
            past_selected_experts_rmpad,
            sequence_parallel=sequence_parallel,
        )
        total_nnz = cu_seqlens[-1]

        # pad to tp_size * cp_size
        if mpu.get_context_parallel_world_size() > 1:
            input_ids_padded = sp_utils.pad_to_sequence_parallel(input_ids_rmpad).transpose(0, 1).contiguous()
            position_ids_padded = sp_utils.pad_to_sequence_parallel(position_ids_rmpad, pad_mode=PadMode.POSITION_IDS).transpose(0, 1).contiguous()

            input_batch = {
                'input_ids':input_ids_padded,
                'position_ids':position_ids_padded
            }
            input_batch = cp_utils.get_batch_on_this_cp_rank(batch=input_batch)

            input_ids_padded = input_batch['input_ids'].contiguous()
            position_ids_padded = input_batch['position_ids'].contiguous()
        else:
            input_ids_padded = sp_utils.pad_to_sequence_parallel(input_ids_rmpad).transpose(0, 1).contiguous()
            position_ids_padded = sp_utils.pad_to_sequence_parallel(position_ids_rmpad, pad_mode=PadMode.POSITION_IDS).transpose(0, 1).contiguous()

        if is_hybrid_model:
            packed_seq_params = build_packed_seq_params_with_seq_idx(
                attention_mask,
                tp_size=mpu.get_tensor_model_parallel_world_size(),
                cp_size=mpu.get_context_parallel_world_size(),
            )
        else:
            packed_seq_params = build_packed_seq_params(
                attention_mask,
                tp_size=mpu.get_tensor_model_parallel_world_size(),
                cp_size=mpu.get_context_parallel_world_size()
            )

        # forward
        if past_selected_experts_on_this_tp_rank is None and output_selected_experts:
            selected_experts = []
            with route_capture(selected_experts, total_nnz):
                logits = model(
                    input_ids=input_ids_padded,
                    attention_mask=None,
                    position_ids=position_ids_padded,
                    packed_seq_params=packed_seq_params,
                )
                if len(selected_experts) == 0:
                    raise RuntimeError("selected_experts is empty, please check hook registration, module type, or if the router has _last_selected_experts.")
                # deal with selected_experts
                all_selected_experts = torch.cat([experts.unsqueeze(1) for experts in selected_experts], dim=1) # (total_nnz, n_layer, topk_experts)
                if sequence_parallel:
                    all_selected_experts = gather_from_sequence_parallel_region(
                        all_selected_experts,
                        group=mpu.get_tensor_and_context_parallel_group(),
                        tensor_parallel_output_grad=False
                    )
                    all_selected_experts = all_selected_experts[:total_nnz]
                
                model.module.module.selected_experts_output.update(
                    selected_experts=all_selected_experts,
                    indices=indices,
                    batch_size=batch_size,
                    sequence_length=seq_len,
                )
        elif past_selected_experts_on_this_tp_rank is not None:
            with routing_replay(past_selected_experts_on_this_tp_rank):
                logits = model(
                    input_ids=input_ids_padded,
                    attention_mask=None,
                    position_ids=position_ids_padded,
                    packed_seq_params=packed_seq_params,
                )
        else:
            logits = model(
                input_ids=input_ids_padded,
                attention_mask=None,
                position_ids=position_ids_padded,
                packed_seq_params=packed_seq_params,
            )

        if post_process and logits_processor is not None and not value_model:
            assert input_ids_rmpad.shape[0] != 1 # should be (total_nnz, 1)
            label = torch.roll(input_ids_rmpad, shifts=-1, dims=0)
            if mpu.get_context_parallel_world_size() == 1:
                logits = logits.transpose(0, 1)[:total_nnz].contiguous()
                output_dict = logits_processor(logits.float(), label)
                output = {k: pad_input(v, indices, batch_size, seq_len) for k, v in output_dict.items()}
            elif mpu.get_context_parallel_world_size() > 1:
                label_padded = sp_utils.pad_to_sequence_parallel(label).transpose(0, 1).contiguous() # (1, total_nnz_padded)
                output_batch = {
                    'label': label_padded,
                }
                output_batch = cp_utils.get_batch_on_this_cp_rank(batch=output_batch)
                label_padded_on_this_cp_rank = output_batch['label'].transpose(0, 1).contiguous() # (total_nnz_padded // cp_size, 1)
                logits = logits.transpose(0, 1).contiguous()
                output = logits_processor(logits.float(), label_padded_on_this_cp_rank)
                cp_group = mpu.get_context_parallel_group()
                for key, value in output.items():
                    value = gather_from_sequence_parallel_region(value, group=cp_group)[:total_nnz].contiguous()
                    value = pad_input(value, indices, batch_size, seq_len)
                    output[key] = value
        elif value_model and post_process:
            assert input_ids_rmpad.shape[0] != 1 # should be (total_nnz, 1)
            label = torch.roll(input_ids_rmpad, shifts=-1, dims=0)
            if mpu.get_context_parallel_world_size() > 1:
                logits = logits.squeeze(0) # (total_nnz // cp, vocab_dim // tp)
                cp_group = mpu.get_context_parallel_group()
                # gather from cp_group along first dim, this is only tested for ulysses!
                logits = gather_from_sequence_parallel_region(logits, group=cp_group).unsqueeze(0) # (1, total_nnz, vocab_dim // tp)
            
            logits = logits.transpose(0, 1)[:total_nnz].contiguous()

            output_dict = {'logits': logits[..., 0]}
            output = {k: pad_input(v, indices, batch_size, seq_len) for k, v in output_dict.items()}
        else:
            output = logits
    else:
        raise NotImplementedError("Non-packed sequence is not supported!")
    return output

def gptmodel_omni_forward(
    model,
    input_ids,
    attention_mask,
    position_ids,
    sequence_parallel,
    multi_modal_inputs,
    value_model=False,
    pack_seqs=True,
    logits_processor=None,
    audio_modality_token_id=None,
    image_modality_token_id=None,
    past_selected_experts=None,
    output_selected_experts=False,
    **kwargs,
):
    """Default forward pass for GPT models with optional sequence packing."""
    pre_process = unwrap_model(model).pre_process
    post_process = unwrap_model(model).post_process
    is_hybrid_model = kwargs.get('is_hybrid_model', False)
    prompt_mask = kwargs.get('prompt_mask', None)
    if pack_seqs:
        batch_size, seq_len = attention_mask.shape[:2]
        # flatten/unpad
        input_ids_rmpad, indices, cu_seqlens, max_seqlen_in_batch, used_seqlens_in_batch = \
            unpad_input(input_ids.unsqueeze(dim=-1), attention_mask)  # (total_nnz, 1)
        position_ids_rmpad, *_ = unpad_input(position_ids.transpose(-1, -2).contiguous(), attention_mask)  # (total_nnz, 1)
        past_selected_experts_rmpad = sp_utils.unpad_reused_tensor(past_selected_experts, indices)
        past_selected_experts_on_this_tp_rank = sp_utils.get_reused_tensor_on_this_tp_and_cp_rank(
            past_selected_experts_rmpad,
            sequence_parallel=sequence_parallel,
        )
        total_nnz = cu_seqlens[-1]

        # pad to tp_size
        input_ids_padded = sp_utils.pad_to_sequence_parallel(input_ids_rmpad).transpose(0, 1).contiguous()
        position_ids_padded = sp_utils.pad_to_sequence_parallel(position_ids_rmpad).transpose(0, 1).contiguous()

        if is_hybrid_model:
            packed_seq_params = build_packed_seq_params_with_seq_idx(
                attention_mask,
                tp_size=mpu.get_tensor_model_parallel_world_size(),
                cp_size=mpu.get_context_parallel_world_size(),
            )
        else:
            packed_seq_params = build_packed_seq_params(
                attention_mask,
                tp_size=mpu.get_tensor_model_parallel_world_size(),
                cp_size=mpu.get_context_parallel_world_size()
            )

        assert audio_modality_token_id is not None or image_modality_token_id is not None, "The modality_token_id should not be None."
        # valid_prompt_lengths = attention_mask[..., :prompt_length].sum(dim=-1)
        audio_pos_masks = create_prompt_token_mask_rmpad(input_ids_padded, audio_modality_token_id, prompt_mask=prompt_mask, attention_mask=attention_mask)
        image_pos_masks = create_prompt_token_mask_rmpad(input_ids_padded, image_modality_token_id, prompt_mask=prompt_mask, attention_mask=attention_mask)

        images, grid_ts, grid_hs, grid_ws = None, None, None, None
        vision_seqlens=None,
        audios, audio_mellens, audio_aftercnnlens, audio_seqlens = None, None, None, None
        speakers, speaker_ids, speaker_pos_masks = None, None, None

        valid_audios, valid_audio_mellens, valid_audio_aftercnnlens, valid_audio_seqlens = [], [], [], []
        valid_images, valid_grid_ts, valid_grid_hs, valid_grid_ws = [], [], [], []
        for inputs in multi_modal_inputs:
            # Skip if the input is an empty list
            if 'images' not in inputs or type(inputs['images']) is list and len(inputs['images']) == 0:
                continue
            if isinstance(inputs['images'], torch.Tensor):
                valid_images.append(inputs['images'])
                valid_grid_ts.append(inputs["grid_ts"])
                valid_grid_hs.append(inputs["grid_hs"])
                valid_grid_ws.append(inputs["grid_ws"])

        if valid_images:
            images = torch.cat(valid_images, dim=0).to(input_ids_padded.device)
            grid_ts = torch.cat(valid_grid_ts, dim=0).to(input_ids_padded.device).tolist()
            grid_hs = torch.cat(valid_grid_hs, dim=0).to(input_ids_padded.device).tolist()
            grid_ws = torch.cat(valid_grid_ws, dim=0).to(input_ids_padded.device).tolist()

        for inputs in multi_modal_inputs:
            # Skip if the input is an empty list
            if 'audios' not in inputs or type(inputs['audios']) is list and len(inputs['audios']) == 0:
                continue
            if isinstance(inputs['audios'], torch.Tensor):
                valid_audios.append(inputs['audios'])
                valid_audio_mellens.append(inputs["audio_mellens"])
                valid_audio_aftercnnlens.append(torch.LongTensor([a_.item() for a_ in inputs["audio_aftercnnlens"]]))
                valid_audio_seqlens.append(inputs["audio_seqlens"])

        if valid_audios:
            audios = torch.cat(valid_audios, dim=0).to(input_ids_padded.device)
            audio_mellens = torch.cat(valid_audio_mellens, dim=0).to(input_ids_padded.device)
            audio_aftercnnlens = torch.cat(valid_audio_aftercnnlens, dim=0).to(input_ids_padded.device)
            audio_seqlens = torch.cat(valid_audio_seqlens, dim=0).to(input_ids_padded.device)
            audio_list = []
            for audio_idx in range(audios.shape[0]):
                audio_list.append(audios[audio_idx][:, :audio_mellens[audio_idx]])
            audios = audio_list

        # forward
        if past_selected_experts_on_this_tp_rank is None and output_selected_experts:
            selected_experts = []
            with route_capture(selected_experts, total_nnz):
                logits = model(
                    input_ids=input_ids_padded,
                    position_ids=None,
                    attention_mask=None,
                    llm_pos_ids=position_ids_padded.unsqueeze(1),
                    packed_seq_params=packed_seq_params,
                    images=images,
                    grid_ts=grid_ts, 
                    grid_hs=grid_hs,
                    grid_ws=grid_ws,
                    image_pos_masks=image_pos_masks,
                    audios=audios,
                    audio_mellens=audio_mellens, 
                    audio_aftercnnlens=audio_aftercnnlens, 
                    audio_seqlens=audio_seqlens, 
                    audio_pos_masks=audio_pos_masks,
                    speakers=speakers,
                    speaker_ids=speaker_ids,
                    speaker_pos_masks=speaker_pos_masks
                )
                if len(selected_experts) == 0:
                    raise RuntimeError("selected_experts is empty, please check hook registration, module type, or if the router has _last_selected_experts.")
                # deal with selected_experts
                all_selected_experts = torch.cat([experts.unsqueeze(1) for experts in selected_experts], dim=1) # (total_nnz, n_layer, topk_experts)
                if sequence_parallel:
                    all_selected_experts = gather_from_sequence_parallel_region(
                        all_selected_experts,
                        group=mpu.get_tensor_and_context_parallel_group(),
                        tensor_parallel_output_grad=False
                    )
                    all_selected_experts = all_selected_experts[:total_nnz]
                
                model.module.module.selected_experts_output.update(
                    selected_experts=all_selected_experts,
                    indices=indices,
                    batch_size=batch_size,
                    sequence_length=seq_len,
                )
        elif past_selected_experts_on_this_tp_rank is not None:
            with routing_replay(past_selected_experts_on_this_tp_rank):
                logits = model(
                    input_ids=input_ids_padded,
                    position_ids=None,
                    attention_mask=None,
                    llm_pos_ids=position_ids_padded.unsqueeze(1),
                    packed_seq_params=packed_seq_params,
                    images=images,
                    grid_ts=grid_ts, 
                    grid_hs=grid_hs,
                    grid_ws=grid_ws,
                    image_pos_masks=image_pos_masks,
                    audios=audios,
                    audio_mellens=audio_mellens, 
                    audio_aftercnnlens=audio_aftercnnlens, 
                    audio_seqlens=audio_seqlens, 
                    audio_pos_masks=audio_pos_masks,
                    speakers=speakers,
                    speaker_ids=speaker_ids,
                    speaker_pos_masks=speaker_pos_masks
                )
        else:
            logits = model(
                input_ids=input_ids_padded,
                position_ids=None,
                attention_mask=None,
                llm_pos_ids=position_ids_padded.unsqueeze(1),
                packed_seq_params=packed_seq_params,
                images=images,
                grid_ts=grid_ts, 
                grid_hs=grid_hs,
                grid_ws=grid_ws,
                image_pos_masks=image_pos_masks,
                audios=audios,
                audio_mellens=audio_mellens, 
                audio_aftercnnlens=audio_aftercnnlens, 
                audio_seqlens=audio_seqlens, 
                audio_pos_masks=audio_pos_masks,
                speakers=speakers,
                speaker_ids=speaker_ids,
                speaker_pos_masks=speaker_pos_masks
            )

        if post_process and logits_processor is not None and not value_model:
            assert input_ids_rmpad.shape[0] != 1 # should be (total_nnz, 1)
            label = torch.roll(input_ids_rmpad, shifts=-1, dims=0)
            if mpu.get_context_parallel_world_size() == 1:
                logits = logits.transpose(0, 1)[:total_nnz].contiguous()
                
                output_dict = logits_processor(logits.float(), label)
                output = {k: pad_input(v, indices, batch_size, seq_len) for k, v in output_dict.items()}
            elif mpu.get_context_parallel_world_size() > 1:
                label_padded = sp_utils.pad_to_sequence_parallel(label).transpose(0, 1).contiguous() # (1, total_nnz_padded)
                output_batch = {
                    'label': label_padded,
                }
                output_batch = cp_utils.get_batch_on_this_cp_rank(batch=output_batch)
                label_padded_on_this_cp_rank = output_batch['label'].transpose(0, 1).contiguous() # (total_nnz_padded // cp_size, 1)
                logits = logits.transpose(0, 1).contiguous()
                output = logits_processor(logits.float(), label_padded_on_this_cp_rank)
                cp_group = mpu.get_context_parallel_group()
                for key, value in output.items():
                    value = gather_from_sequence_parallel_region(value, group=cp_group)[:total_nnz].contiguous()
                    value = pad_input(value, indices, batch_size, seq_len)
                    output[key] = value
        elif value_model and post_process:
            assert input_ids_rmpad.shape[0] != 1 # should be (total_nnz, 1)
            label = torch.roll(input_ids_rmpad, shifts=-1, dims=0)

            logits = logits.transpose(0, 1)[:total_nnz].contiguous()

            output_dict = {'logits': logits[..., 0]}
            output = {k: pad_input(v, indices, batch_size, seq_len) for k, v in output_dict.items()}
        else:
            output = logits
    else:
        raise NotImplementedError("Non-packed sequence is not supported!")
    return output

def hybridmodel_forward(
    model,
    input_ids,
    attention_mask,
    position_ids,
    sequence_parallel,
    value_model=False,
    pack_seqs=True,
    logits_processor=None,
    past_selected_experts=None,
    output_selected_experts=False,
    **kwargs,
):
    """Default forward pass for Hybrid models with optional sequence packing."""
    kwargs['is_hybrid_model'] = True
    output = gptmodel_forward(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        sequence_parallel=sequence_parallel,
        value_model=value_model,
        pack_seqs=pack_seqs,
        logits_processor=logits_processor,
        past_selected_experts=past_selected_experts,
        output_selected_experts=output_selected_experts,
        **kwargs,
    )
    return output


def hybridmodel_omni_forward(
    model,
    input_ids,
    attention_mask,
    position_ids,
    sequence_parallel,
    value_model=False,
    pack_seqs=True,
    logits_processor=None,
    past_selected_experts=None,
    output_selected_experts=False,
    **kwargs,
):
    """Default forward pass for Hybrid models with optional sequence packing."""
    kwargs['is_hybrid_model'] = True
    output = gptmodel_omni_forward(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        sequence_parallel=sequence_parallel,
        value_model=value_model,
        pack_seqs=pack_seqs,
        logits_processor=logits_processor,
        past_selected_experts=past_selected_experts,
        output_selected_experts=output_selected_experts,
        **kwargs,
    )
    return output
