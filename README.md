# MoE Router Replay (Routed-Experts Replay) — Implementation Reference

A self-contained extract of the **MoE router-replay** feature from `verl-qwen`, so it can be
ported into another `verl` tree without reading the whole repo.

In the codebase this feature is called **"reuse rollout router" (rrr)** / **routed-experts replay**.
All source under `src/` is copied **verbatim** and keeps its original `verl/...` import path, so you
can diff it against your own tree or drop the files in and resolve imports.

> Scope note: this is **routed-experts replay** (reuse the MoE gate's top-k expert choices between
> rollout and training). It is **not** the "rollout *request* router replay" for the SGLang
> `sgl_router` / partial-rollout paths — that is still an unimplemented `#TODO` in the original repo
> (`sglang_server.py` / `partial_rollout.py`) and is intentionally excluded here.

---

## 1. Why this exists (the problem it solves)

MoE layers pick top-k experts per token via a gate (`torch.topk` over router logits). That choice is
**not bit-identical** between the inference engine (SGLang, used for rollout) and the training
forward (Megatron/mcore). Different expert routing → different activations → the training-time
`old_log_prob` (and the policy log-prob) no longer matches the distribution the tokens were actually
sampled from.

For importance-sampling-based RL (GRPO/PPO), that mismatch biases the ratio `π_new/π_old` and hurts
training stability. **Router replay** fixes this by recording the experts the gate selected **during
rollout** and forcing the **training forward** to reuse the exact same experts — so only the parts of
the network that should change are optimized, and the router decisions are held fixed (or optimized
consistently).

> If you use GSPO / sequence-loss GRPO you generally do **not** need this (see the note next to
> `use_sequence_loss` in `ppo_megatron_trainer.yaml`).

---

## 2. End-to-end dataflow

```
ROLLOUT (SGLang)                          PACK / ALIGN                 TRAINING (Megatron / mcore)
─────────────────                         ────────────                 ───────────────────────────
gate top-k per token, per layer
        │
        │ enable_return_routed_experts=True
        ▼
experts → base64(int32) in meta_info
"routed_experts"                          extract_routed_experts_
        │                                 from_meta_info()  ──► np.int32
        │  (sglang_rollout.py:579 sets    reshape (-1, num_layers,
        │   meta_info["replay_rollout_     topk)
        │   experts"]=True)                       │
        │                                  pad_rollout_returned_experts_
        │                                  _centered / _aligned()
        │                                  → (max_len, num_layers, topk)
        ▼                                         │
DataProto.meta_info /                      stored in batch as
non_tensor "routed_experts"                'past_selected_experts'
                                                  │
                                                  ▼
                                           reuse_selected_experts=True
                                                  │
                                           parallel_decoder: skip torch.topk,
                                           use past_selected_experts instead
                                                  │
                                           compute_log_prob / update_actor
                                           with identical expert routing
```

One-liner: **SGLang records per-token per-layer top-k experts → base64 into `meta_info` → `rrr_utils`
decodes + pads into `past_selected_experts` in the batch → the Megatron decoder skips its own `topk`
and replays those experts during `compute_log_prob`, so log-probs are computed under the same routing
used to generate.**

---

## 3. Config flags (how to turn it on)

Two ends must both be enabled — one for producing experts at rollout, one for consuming them at train.

| Flag | File | Meaning |
|---|---|---|
| `actor_rollout_ref.rollout.enable_return_routed_experts` | `src/verl/trainer/config/ppo_megatron_trainer.yaml:190` | Rollout side: ask SGLang to return selected experts in `meta_info`. |
| `actor.reuse_selected_experts` | `src/verl/trainer/config/ppo_megatron_trainer.yaml:94` | Train side: reuse the **selected experts** (top-k indices). Router can still be optimized. |
| `actor.reuse_router_logits` | `src/verl/trainer/config/ppo_megatron_trainer.yaml:93` | Alternative: reuse the raw **router logits** instead of the discrete indices. |

Constraints (enforced in `megatron_workers.py:248-268`):
- `reuse_router_logits` and `reuse_selected_experts` **cannot both be True**.
- Only supported on the **gptmodel/mcore** path (not the legacy non-gptmodel path).
- `sequence_length` must be divisible by `tp_size` (needed for the sequence-parallel gather of the
  experts tensor).

---

## 4. File map (by pipeline stage)

Legend: **[core]** = file exists mainly for this feature; **[shared]** = large multi-purpose file,
only the listed lines are relevant.

### Stage A — Core utility
| File | Key lines | Role |
|---|---|---|
| `src/verl/utils/rrr_utils.py` **[core]** | whole file | `extract_routed_experts_from_meta_info` (base64→`np.int32`); `pad_rollout_returned_experts_centered` and `_aligned` (pad experts to `(max_len, num_layers, topk)` with prompt/response alignment). |

### Stage B — Rollout produces experts (SGLang)
| File | Key lines | Role |
|---|---|---|
| `src/verl/workers/rollout/sglang_rollout/sglang_rollout.py` **[shared]** | 578-580 | Sets `meta_info["replay_rollout_experts"]=True` when `enable_return_routed_experts`; SGLang returns experts base64 in `meta_info`. |

### Stage C — Agentic / TITO path: propagate + pack into the batch
| File | Key lines | Role |
|---|---|---|
| `src/verl/workers/agentic/simple_assistant.py` **[shared]** | 44, 109-152 | Requests `return_routed_experts`, calls `extract_routed_experts_from_meta_info`, reshapes to `(-1, num_layers, num_experts_per_tok)`, passes to `finalize(...)`. |
| `src/verl/workers/agentic/schemas.py` **[shared]** | 14, 54, 184-227 | `routed_experts` field on the message item; `finalize()` calls `pad_rollout_returned_experts_centered`. |
| `src/verl/workers/agentic/tito/schema.py` **[shared]** | 47-49 | Per-turn `routed_experts` on assistant messages. |
| `src/verl/workers/agentic/tito/tito_manager_swe.py` **[shared]** | 7, 24-45, 154-201 | Concatenates per-turn experts across a trajectory (`pad_rollout_returned_experts_aligned`). |
| `src/verl/workers/agentic/tito/tito_manager_cua.py`, `tito_manager_cua_traj_slicing.py` **[shared]** | grep `routed_experts` | Same packing for the CUA agent. |
| `src/verl/workers/agentic/swe_agent/swe_agent_tito.py`, `cua/cua_tito.py`, `cua/cua_tito_traj_slicing.py` **[shared]** | grep `routed_experts` | Agent-specific glue that carries experts through. |
| `src/verl/workers/agentic/base.py` **[shared]** | 312-313 | On non-stream aggregation, sets `replay_rollout_experts` in the collated `meta_info`. |

### Stage D — Trainer orchestration
| File | Key lines | Role |
|---|---|---|
| `src/verl/trainer/ppo/ray_trainer.py` **[shared]** | 1868-1871 | Reads/logs `replay_rollout_experts` right before `compute_log_prob`. |
| `src/verl/utils/torch_functional.py` **[shared]** | 218 | Special-cases the `past_selected_experts` key during batch collation/reshape. |

### Stage E — Training-side consumption (Megatron forward reuses experts)
| File | Key lines | Role |
|---|---|---|
| `src/verl/workers/actor/megatron_actor.py` **[shared]** | 204, 287-345, 411-412, 1084-1213, 1342-1355 | Selects `past_selected_experts` into the micro-batch; gather/rmpad/transpose across sequence-parallel ranks; passes into forward; captures experts when `output_selected_experts`; forces `reuse_selected_experts=True` in `update_actor`. |
| `src/verl/workers/critic/megatron_critic.py` **[shared]** | 153, 163 | Critic forward takes the same `reuse_selected_experts` / `output_selected_experts` args. |
| `src/verl/workers/megatron_workers.py` **[shared]** | 248-268, 836 | Validates the flag combination; wires it into the worker config. |
| `src/verl/models/mcore/model_forward.py` **[core-ish]** | 44-105 | `past_selected_experts` / `output_selected_experts` params; `route_capture(...)` context manager records the gate's picks; unpad/redistribute experts to the right TP+CP rank. |
| `src/verl/models/qwen2_moe/megatron/layers/parallel_decoder.py` **[core]** | 73-105 | **The replay switch**: if `past_selected_experts is not None`, skip `torch.topk` and use the replayed experts; else compute normally. |
| `src/verl/models/qwen2_moe/megatron/modeling_qwen2_moe_megatron.py` **[core]** | 66-85 | `SelectedExpertsOutput` container: `update()` pads + chunks experts across sequence-parallel ranks and stores them on CPU; `clear()` resets. |

### Stage F — Tests / reference harness
| File | Role |
|---|---|
| `tests/gptmodel/reuse_selected_experts/test_gptmodel.py`, `test_gptmodel_with_cp.py`, `test_hybridmodel.py`, `test_hybridmodel_with_cp.py`, `test_vl_model.py` | End-to-end: run a forward with `output_selected_experts`, feed them back as `past_selected_experts`, assert the replay forward matches. `_with_cp` covers context parallel; `test_vl_model` covers the VL model. |
| `tests/gptmodel/reuse_selected_experts/utils.py`, `prepare_verl.py` | Shared harness + env setup for the above. |

---

## 5. Data shapes & padding conventions (from `rrr_utils.py`)

- Experts tensor shape: `(routed_experts_len, num_layers, topk)` where `routed_experts_len = seq_len - 1`
  (one routing decision per token, offset by one for next-token prediction).
- `pad_rollout_returned_experts_centered(...)`: lays out as `[prompt_left_pad | prompt | response | resp_right_pad]`
  to align with a centered prompt/response layout (`max_prompt_len`, `max_response_len`).
- `pad_rollout_returned_experts_aligned(..., left_pad, truncation)`: single-`max_length` layout with
  left/right pad and left/right truncation — used by the TITO trajectory packers.
- SGLang encodes as `pybase64.b64encode(expert_tensor.numpy().tobytes())` of an `int32` array; decode
  with `np.frombuffer(..., dtype=np.int32)` then `reshape(-1, num_layers, topk)`.

---

## 6. Porting checklist (for the colleague)

To enable routed-experts replay in another `verl`:

1. **Add `rrr_utils.py`** (`src/verl/utils/rrr_utils.py`) — no external deps beyond `numpy`, `torch`,
   `pybase64`.
2. **Rollout produce**: ensure your SGLang integration returns experts in `meta_info["routed_experts"]`
   and set `meta_info["replay_rollout_experts"]` (see `sglang_rollout.py:578-580`). This assumes your
   SGLang build supports `return_routed_experts` in the generate payload.
3. **Model forward**: port the `past_selected_experts` / `output_selected_experts` plumbing in
   `model_forward.py` and the **replay switch** in `parallel_decoder.py:99-105`, plus the
   `SelectedExpertsOutput` container in `modeling_qwen2_moe_megatron.py`.
4. **Actor/critic**: port the `past_selected_experts` selection + sequence-parallel gather in
   `megatron_actor.py` (lines noted above) and the arg passthrough in `megatron_critic.py`.
5. **Config + validation**: add the three flags to your trainer YAML and the guard in
   `megatron_workers.py:248-268`.
6. **(Optional) Agentic/TITO**: only needed if you train multi-turn agents; port the `schemas.py` /
   `tito_manager_*` packing.
7. **Verify** with the `tests/gptmodel/reuse_selected_experts/` harness (needs GPUs + Megatron).

---

## 7. Known limitations / not included

- **gptmodel/mcore only.** The legacy non-gptmodel path is explicitly rejected in `megatron_workers.py`.
- `reuse_router_logits` and `reuse_selected_experts` are mutually exclusive.
- Requires `sequence_length % tp_size == 0`.
- The **SGLang request-router replay** (`sgl_router` / partial-rollout / agent) is a separate,
  unimplemented `#TODO` in the source repo and is **not** part of this bundle.
- These are copies for reference/porting; they are not a standalone runnable package — imports still
  point at a full `verl` install.

---

## 8. License & attribution

The redistributed source files under `src/` and `tests/` are **verbatim, unmodified** copies of files
from **[verl-qwen](https://github.com/ZeonLap/verl-qwen)** (a fork of
[verl](https://github.com/volcengine/verl)), licensed under the **Apache License, Version 2.0**.

- Full license text: [`LICENSE`](./LICENSE)
- Attribution and change statement: [`NOTICE`](./NOTICE) — *Copyright 2023-2024 Bytedance Ltd. and/or its affiliates.*

`README.md` and `NOTICE` are new material added by this repository. No upstream source file has been
altered.

---

*Generated as a reference extract from `verl-qwen`. Line numbers refer to the verbatim copies under
`src/` (identical to the originals at extraction time).*
