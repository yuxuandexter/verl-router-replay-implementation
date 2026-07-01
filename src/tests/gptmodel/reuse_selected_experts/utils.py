import os
import copy
import torch

from verl.models.mcore import get_mcore_forward_fn
from verl.utils.megatron_utils import init_megatron_optim_config
from verl.utils.megatron.tensor_parallel import vocab_parallel_log_probs_from_logits, vocab_parallel_entropy
from verl.utils.megatron.optimizer import get_megatron_optimizer, get_optimizer_param_scheduler


def gen_input(tokenizer, step=1):
    batch_size, seq_len = (3, 16)
    if step == 1:
        texts = [
            "Hello, world!",
            "What is the capital of France?",
            "Hello, world!",
        ]
    elif step == 2:
        texts = [
            "What is Alibaba?"
            "Who are you?"
            "Please explain artificial intelligence to me."
        ]
    else:
        raise ValueError("step must be 1 or 2")
    encoded = tokenizer(
        texts,
        padding='max_length',  # 或 'longest'/'do_not_pad'
        max_length=seq_len,
        truncation=True,
        return_tensors="pt"
    )
    input_ids = encoded['input_ids'].to("cuda")
    attention_mask = encoded['attention_mask'].to("cuda")
    position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
    return input_ids, attention_mask, position_ids, batch_size, seq_len


def build_optimizer_and_lr_scheduler(hydra_config, model):
    optim_config = init_megatron_optim_config(hydra_config.actor_rollout_ref.actor.optim)
    optimizer = get_megatron_optimizer(model=model, config=optim_config)
    lr_scheduler = get_optimizer_param_scheduler(optimizer, hydra_config.actor_rollout_ref.actor)
    return optimizer, lr_scheduler


def check_consistency_for_tensor(tensor1, tensor2, name="consistency"):
    diff = (tensor1 - tensor2).abs()
    max_diff = diff.max().item()
    print(f"{name}: max diff={max_diff}")
    assert max_diff == 0, f"expect consistent {name}, got {max_diff} ({tensor1} and {tensor2})."


def check_consistency(value1, value2, name="consistency"):
    if isinstance(value1, list) and isinstance(value2, list):
        for tensor1, tensor2 in zip(value1, value2):
            check_consistency_for_tensor(tensor1, tensor2, name)
    else:
        check_consistency_for_tensor(value1, value1, name)


def check_relative_diff_for_num(num1, num2, name="relative_diff", eps=0.1):
    assert num1 >= 0 and num2 >= 0, f"check_relative_diff is only valid for non-negative values, got {num1} and {num2}"
    min_num = min(num1, num2)
    max_num = max(num1, num2)
    if min_num == 0:
        min_num += 1e-5
    relative_diff = (max_num - min_num) / min_num
    if relative_diff > eps:
        raise AssertionError(f"[{name}]: Relative difference is too large for {num1} and {num2}.")
    return
    

def check_relative_diff(value1, value2, name="relative_diff", eps=0.1):
    if isinstance(value1, list) and isinstance(value2, list):
        for num1, num2 in zip(value1, value2):
            check_relative_diff_for_num(num1, num2, name, eps)
    else:
        check_relative_diff_for_num(value1, value1, name, eps)


def check_non_zeros_tensor(tensor1, tensor2, name="non_zeros", eps=20):
    if tensor1.shape != tensor2.shape:
        raise AssertionError(f"expect {name} to have same shape, got {tensor1.shape} and {tensor2.shape}")

    mask_a = tensor1.ne(0).to(torch.bool).cpu()
    mask_b = tensor2.ne(0).to(torch.bool).cpu()
    diff_mask = mask_a ^ mask_b
    diff_idx = diff_mask.nonzero(as_tuple=False)

    # 3) 真正的断言基于 diff_idx 是否为空
    assert diff_idx.shape[0] <= eps, (
        f"[rank={torch.distributed.get_rank()}] {name}: non-zero index is not consistent: diff_idx={diff_idx}, "
        f"num_diff={diff_idx.shape[0]}"
    )

def check_non_zeros(value1, value2, name="non_zeros", eps=20):
    if isinstance(value1, list) and isinstance(value2, list):
        for tensor1, tensor2 in zip(value1, value2):
            check_non_zeros_tensor(tensor1, tensor2, name, eps=eps)
    else:
        check_non_zeros_tensor(value1, value2, name, eps=eps)


def forward_mcore_model(test_model, mcore_model, hf_config, tokenizer, step=1, past_selected_experts=None, output_selected_experts=False):
    input_ids, attention_mask, position_ids, batch_size, seq_len = gen_input(tokenizer, step=step)
    forward_fn = get_mcore_forward_fn(hf_config)

    def logits_processor(logits, label):
        with torch.no_grad():
            entropy = vocab_parallel_entropy(logits) # (total_nnz, 1)
        log_probs = vocab_parallel_log_probs_from_logits(logits, label) # (total_nnz, 1)
        return {
            'log_probs': log_probs,
            'entropy': entropy,
            'logits': logits,
        }
    
    kwargs = {}
    # for vl model, ignore image inputs
    if hf_config.architectures[0] in ["Qwen3_VLForConditionalGeneration", "Qwen3VLForConditionalGeneration", "Qwen3_VL_MOEForConditionalGeneration", "Qwen3VLMoeForConditionalGeneration"]:
        multi_modal_kwargs = {
            "multi_modal_inputs": [],
            "audio_modality_token_id": tokenizer.convert_tokens_to_ids("<|audio_pad|>"), 
            "image_modality_token_id": tokenizer.convert_tokens_to_ids("<|image_pad|>"),
        }
        kwargs.update(multi_modal_kwargs)

        position_ids = position_ids.view(batch_size, 1, -1).expand(batch_size, 3, -1)

    mcore_output = forward_fn(
        mcore_model[0],
        input_ids,
        attention_mask,
        position_ids,
        sequence_parallel=True,
        value_model=False,
        pack_seqs=True,
        logits_processor=logits_processor,
        past_selected_experts=past_selected_experts,
        output_selected_experts=output_selected_experts,
        **kwargs,
    )
    return mcore_output


def load_output_and_selected_experts(save_dir):
    output = torch.load(os.path.join(save_dir, f'output_{torch.distributed.get_rank()}.pt'))
    selected_experts = torch.load(os.path.join(save_dir, f'selected_experts_{torch.distributed.get_rank()}.pt'))
    return output, selected_experts

def save_output_and_selected_experts(save_dir, output, selected_experts):
    os.makedirs(save_dir, exist_ok=True)
    output_save_path = os.path.join(save_dir, f'output_{torch.distributed.get_rank()}.pt')
    torch.save(output, output_save_path)
    selected_experts_save_path = os.path.join(save_dir, f'selected_experts_{torch.distributed.get_rank()}.pt')
    torch.save(selected_experts, selected_experts_save_path)

def extract_selected_experts(selected_experts):
    if len(selected_experts) > 1:
        selected_experts = torch.cat(selected_experts, dim=0)
    else:
        selected_experts = selected_experts[0]
    return selected_experts


def get_output_and_selected_experts(args, test_model, mcore_model, hf_config, tokenizer, step=1, cp_size=1, past_selected_experts=None, output_selected_experts=False):
    save_dir = args.save_dir
    gptmodel_save_dir = os.path.join(save_dir, test_model, f'reuse_selected_experts_output/gptmodel_step_{step}_cp_{cp_size}')
    if os.path.exists(gptmodel_save_dir):
        gptmodel_output, gptmodel_selected_experts = load_output_and_selected_experts(gptmodel_save_dir)
        for key in ['log_probs', 'entropy']:
            gptmodel_output[key] = gptmodel_output[key].squeeze(-1)
    else:
        gptmodel_output = forward_mcore_model(test_model, mcore_model, hf_config, tokenizer, step=step, past_selected_experts=past_selected_experts, output_selected_experts=output_selected_experts)
        gptmodel_selected_experts_output = mcore_model[0].module.module.selected_experts_output
        gptmodel_selected_experts = copy.deepcopy(gptmodel_selected_experts_output.selected_experts)
        mcore_model[0].module.module.selected_experts_output.clear()
        gptmodel_selected_experts = extract_selected_experts(gptmodel_selected_experts)
        save_output_and_selected_experts(gptmodel_save_dir, gptmodel_output, gptmodel_selected_experts)
    return gptmodel_output, gptmodel_selected_experts
