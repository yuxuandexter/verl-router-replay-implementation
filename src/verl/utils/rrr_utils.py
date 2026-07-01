import numpy as np
import torch
import pybase64

def extract_routed_experts_from_meta_info(data):
    # sgl return pybase64.b64encode(expert_tensor.numpy().tobytes()).decode('utf-8')
    routed_experts_base64 = data["meta_info"].get("routed_experts", None)
    routed_experts = np.frombuffer(pybase64.b64decode(routed_experts_base64.encode('utf-8')), dtype=np.int32)
    return routed_experts

def pad_rollout_returned_experts_centered(
    routed_experts: torch.Tensor,
    output_len: int,
    max_prompt_len: int,
    max_response_len: int,
):
    # e.g. max_prompt_len 2k, max_response_len 32k
    #                                    2k  |  32k
    #                   [..., pad | prompt  | response | pad, ...]
    # output shape like [0,...,0, [input experts], [output experts],...,0]
    routed_experts_len, num_layers, topk = routed_experts.shape
    padding = torch.zeros(1, num_layers, topk, dtype=routed_experts.dtype, device=routed_experts.device)
    
    seq_len = routed_experts_len + 1
    output_routed_experts_len = output_len - 1
    prompt_len = seq_len - output_len
    prompt_pad_needed = max(0, max_prompt_len - prompt_len)
    resp_pad_needed = max(0, max_response_len - output_routed_experts_len)
    prompt_left_pad = padding.repeat(prompt_pad_needed, 1, 1)  # (P, L, K)
    resp_right_pad = padding.repeat(resp_pad_needed, 1, 1)     # (R, L, K)
    padded_routed_experts = torch.cat([prompt_left_pad,routed_experts,resp_right_pad], dim=0)

    return padded_routed_experts

def pad_rollout_returned_experts_aligned(
    routed_experts: torch.Tensor,
    max_length: int,
    left_pad=True,
    truncation="left",
):
    """
    routed_experts shape: (routed_experts_len, num_layers, topk)
    seq_len = len(prompt) + len(response)
    routed_experts_len = seq_len - 1

    case: left_pad=False, truncation="right", seq_len < max_length
    input_ids: [prompt | response | pad, ...]
    routed_experts length: [seq_len - 1, 1, max_length - seq_len]
    routed_experts output shape like: [[routed_experts] | 0 | 0, ..., 0, ]
    """
    routed_experts_len, num_layers, topk = routed_experts.shape
    device = routed_experts.device
    dtype = routed_experts.dtype
    
    seq_len = routed_experts_len + 1
    padding = torch.zeros((1, num_layers, topk), dtype=dtype, device=device)
    routed_experts = torch.cat((routed_experts, padding), dim=0)

    if seq_len < max_length:
        pad_length = max_length - seq_len
        pad_array = torch.zeros((pad_length, num_layers, topk), dtype=dtype, device=device)
        if left_pad:
            routed_experts = torch.cat((pad_array, routed_experts), dim=0)
        else:
            routed_experts = torch.cat((routed_experts, pad_array), dim=0)
    elif seq_len > max_length:
        if truncation == "left":
            routed_experts = routed_experts[-max_length:]
        elif truncation == "right":
            routed_experts = routed_experts[:max_length]
        else:
            raise NotImplementedError(f'Unknown truncation method {truncation}')
    return routed_experts