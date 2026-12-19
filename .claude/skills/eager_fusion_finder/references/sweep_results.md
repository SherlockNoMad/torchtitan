# Eager fusion finder sweep: `@kernel_override` points across torchtitan models

Snapshot of 2026-12-19. The captures ran on torchtitan `main` at `1b6a536f`
(2026-12-18). Each override point is one PR on the
[SherlockNoMad/torchtitan](https://github.com/SherlockNoMad/torchtitan) fork, based on
its `kernel-override` branch (`a2dd293f`: [pytorch/torchtitan#6772](https://github.com/pytorch/torchtitan/pull/6772) on that `main`).
Kernels for the declared names go to
[SherlockNoMad/torchtitan_kernels](https://github.com/SherlockNoMad/torchtitan_kernels).

Before proposing a new point, check the tables below: the declared names, the
functions already sized, and the ones ruled out. `#1` to `#37` are PRs on the
fork; four-digit numbers are pytorch/torchtitan PRs and issues.

## Results

- **72 captures**: every model family with a trainable recipe, including its
  largest flavor, under the fake process group across its distributed recipes (TP, CP,
  PP first and last stage, EP with all-to-all and Dist-MoE, MXFP8 and NVFP4, varlen
  and flex, packed multimodal). 67 are production-size; 5 are debug models that
  validated the tool.
- **35 override points**, one PR each ([#2](https://github.com/SherlockNoMad/torchtitan/pull/2), [#4](https://github.com/SherlockNoMad/torchtitan/pull/4) to [#37](https://github.com/SherlockNoMad/torchtitan/pull/37)). Each is worth at least 1% of
  one captured step for a kernel at the HBM roofline; [#5](https://github.com/SherlockNoMad/torchtitan/pull/5) and [#31](https://github.com/SherlockNoMad/torchtitan/pull/31) are borderline.
  [#1](https://github.com/SherlockNoMad/torchtitan/pull/1) is the `@kernel_override` mechanism (copy of [pytorch/torchtitan#6772](https://github.com/pytorch/torchtitan/pull/6772)); [#3](https://github.com/SherlockNoMad/torchtitan/pull/3) is
  the tool.
- **Largest**: Flux RoPE ([#25](https://github.com/SherlockNoMad/torchtitan/pull/25), up to 35%), Inkling 2 short convolution ([#9](https://github.com/SherlockNoMad/torchtitan/pull/9), 20%),
  DeepSeek V4 HC post mixing ([#7](https://github.com/SherlockNoMad/torchtitan/pull/7), 19%) and the MoE token combine ([#2](https://github.com/SherlockNoMad/torchtitan/pull/2), 13 to 15% on
  the large Qwen MoEs and Kimi K2.5).
- **Coverage check**: with the tool as it is now, every function at 1% or more
  of a captured step maps to one of these PRs, to an existing
  compiled region, or to a finding in
  [Findings that are not override points](#findings-that-are-not-override-points).
  The nearest miss is the all-to-all permute at 0.96%.
- **Every PR** shows loss and grad_norm bitwise identical to its base over 10
  deterministic steps of a debug recipe that runs the function (no kernel ships;
  the decorated function runs unchanged). Each documents the kernel contract:
  shapes, dtypes, aliasing, and what the backward must return.

## How a gain is estimated

1. **Capture one eager step** (`scripts/eager_capture.py`). A `TorchDispatchMode`
   labels every ATen op with a profiler range and records its module path, the
   Python function that issued it, and its phase (forward, recompute, backward;
   backward ops map to their forward op through the autograd sequence number). The
   profiler attributes each kernel to its op. `local_compile` regions are cleared so
   their glue shows; `recipe_local_compile.json` keeps the recipe's list.
2. **Fake process group.** One GPU runs rank 0 of the full logical world (or another
   pipeline stage with `FAKE_PP_RANK`) at its real per-rank shapes. Collectives do
   nothing, so the step is compute only.
3. **Classify.** GEMMs, attention, collectives and fused MoE kernels are hard time,
   left alone. Everything else is glue.
4. **Roofline.** Each glue op's ideal time is its bytes read and written over the
   measured HBM bandwidth (6.83 TB/s on GB300, `measure_hbm_bandwidth.py`).
5. **Gap and gain.** For one function, over all its calls and phases:
   `gap = measured - hard - roofline`, and `gain = gap / GPU busy time of the step`.
   This is what one kernel at the roofline would save, end to end.
6. **Bracket.** The GPUs were shared with other jobs, which inflates kernel times,
   so captured gains are upper bounds. Most PRs re-time the function alone on an
   idle GPU. The lower bound divides the idle gap by the captured busy time, which
   assumes the rest of the step was not inflated; the upper bound assumes the rest
   was inflated as much as the function. The ranges below are those brackets.

A function inside a default `local_compile` region runs compiled in production.
For those, only the part outside the region is a gain over production; the PRs
state both numbers.

## Override points, ranked

Ranked by each PR's headline gain over production: the largest share of a
captured step it reports for a kernel at the roofline. Names are the
`@kernel_override` names a kernel library registers against.

| rank | PR | name | function | headline gain (capture) | other captures and bracket | upstream overlap |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | [#25](https://github.com/SherlockNoMad/torchtitan/pull/25) | `flux_apply_rope` | `flux/layers.py` `apply_rope` | 35.4% Flux dev MXFP8 | MXFP8 23.5 to 35.4%, BF16 14.6 to 27.1%; the idle gap (429 ms) is 30% of [#6612](https://github.com/pytorch/torchtitan/pull/6612)'s unshared 1,440 ms step | [#6612](https://github.com/pytorch/torchtitan/pull/6612) (draft): `flux_rope` region, -22.4% wall clock |
| 2 | [#9](https://github.com/SherlockNoMad/torchtitan/pull/9) | `inkling2_short_convolution` | `inkling2/attention.py` `_local_short_convolution` | 19.7% Inkling 2 2-small, FSDP 256 x EP 64 | 12.9 to 19.7% | [#6748](https://github.com/pytorch/torchtitan/pull/6748) (open): Attention Gym `causal_conv1d` |
| 3 | [#7](https://github.com/SherlockNoMad/torchtitan/pull/7) | `deepseek_v4_hc_post` | `deepseek_v4/mhc.py` HC post mixing | 18.6% DeepSeek V4 pro, FSDP 512 x EP 64 | 7.7% at TP 8; 13.5% of V4 flash | [#5195](https://github.com/pytorch/torchtitan/pull/5195) (draft): compiles HcPre / HcPost / HcHead |
| 4 | [#2](https://github.com/SherlockNoMad/torchtitan/pull/2) | `moe_weighted_gather_sum` | `common/moe/token_dispatcher.py` `_weighted_gather_sum` | 14.9% Qwen3.5-397B-A17B | 13.3 to 14.5% Qwen3-235B, Qwen3.6-35B, Qwen3.8-2.4T, Kimi K2.5 (Qwen3-235B idle bracket 7.2 to 14.5%); 4.6 to 5.6% gpt-oss, Kimi K3.1, Inkling 2; 2.7% DeepSeek V4 | [#5382](https://github.com/pytorch/torchtitan/pull/5382), [#5518](https://github.com/pytorch/torchtitan/pull/5518) (drafts); [#5719](https://github.com/pytorch/torchtitan/pull/5719) (open): combine as a `torch.library` op |
| 5 | [#21](https://github.com/SherlockNoMad/torchtitan/pull/21) | `cos_sin_vision_rope` | `common/rope.py` `CosSinVisionRoPE.apply_rotary_emb` | 7.4% Qwen3.6-35B packed multimodal | 7.2% idle; ~0% with the shipped one-image-per-microbatch recipes | [#6610](https://github.com/pytorch/torchtitan/pull/6610) (draft): compiles `CosSinVisionRoPE.forward` |
| 6 | [#17](https://github.com/SherlockNoMad/torchtitan/pull/17) | `sparse_indexer_teacher` | `deepseek_v4/compressor.py` indexer loss teacher | 6.7% DeepSeek V4 pro TP 8, outside the compiled region | 1.2 to 1.8% at FSDP layouts (V4, Kimi K3.1); 6.2 to 9.6% against eager | [#6791](https://github.com/pytorch/torchtitan/pull/6791) (open): moves the indexer; [#5863](https://github.com/pytorch/torchtitan/pull/5863) (draft) |
| 7 | [#36](https://github.com/SherlockNoMad/torchtitan/pull/36) | `moe_permute_and_pad` | `common/moe/token_dispatcher.py` TorchAO `_permute` | 6.5% DeepSeek V3 671B NVFP4, TorchAO dispatcher | no shipped recipe runs it (production uses HybridEP); the CI MXFP8/NVFP4 debug recipes do | none |
| 8 | [#8](https://github.com/SherlockNoMad/torchtitan/pull/8) | `deepseek_v4_hc_split_sinkhorn` | `deepseek_v4/mhc.py` Sinkhorn split | 6.3% DeepSeek V4 pro TP 8 | 2.2% FSDP 512; 2.5% V4 flash | [#5199](https://github.com/pytorch/torchtitan/pull/5199) (draft): rewrites the loop under compile |
| 9 | [#33](https://github.com/SherlockNoMad/torchtitan/pull/33) | `layer_norm` | `common/nn_modules.py` `_layer_norm` | 5.4% Qwen3.6-35B packed multimodal (ViT) | narrow bracket (capture matches idle) | [#6612](https://github.com/pytorch/torchtitan/pull/6612) (draft) touches Flux's LayerNorm modules |
| 10 | [#26](https://github.com/SherlockNoMad/torchtitan/pull/26) | `flux_cat_attn_gelu` | `flux/layers.py` `_cat_attn_and_gelu` | 5.4% Flux dev BF16 | 3.1% BF16 / 5.0% MXFP8 at idle timings | [#6612](https://github.com/pytorch/torchtitan/pull/6612) (draft): `flux_single_cat_gelu` region |
| 11 | [#4](https://github.com/SherlockNoMad/torchtitan/pull/4) | `moe_sort_routes_by_expert` | `common/moe/token_dispatcher.py` `_sort_routes_by_expert` | 5.3% gpt-oss-120b | 1.5 to 5.3% gpt-oss; 1.4 to 3.2% Qwen3-235B | [#5382](https://github.com/pytorch/torchtitan/pull/5382), [#5518](https://github.com/pytorch/torchtitan/pull/5518) (drafts) |
| 12 | [#27](https://github.com/SherlockNoMad/torchtitan/pull/27) | `flux_adaln_modulate` | `flux/layers.py` `_adaln_modulate` | 4.9% Flux dev MXFP8, at idle timings | 3.0 to 3.6% BF16; the MXFP8 upper bound is not measured | [#6612](https://github.com/pytorch/torchtitan/pull/6612) (draft): `flux_adaln` region, -4.3% wall clock |
| 13 | [#18](https://github.com/SherlockNoMad/torchtitan/pull/18) | `inkling2_message_gate_input` | `inkling2/model.py` `_message_gate_input` | 4.5% Inkling 2 2-mini | 3.4 to 4.5% | none |
| 14 | [#30](https://github.com/SherlockNoMad/torchtitan/pull/30) | `flux_qkv_split_qk_norm` | `flux/layers.py` `_split_qkv_and_qk_norm` | 4.5% Flux dev MXFP8 | MXFP8 2.6 to 4.5%; BF16 1.6 to 2.7% | [#6612](https://github.com/pytorch/torchtitan/pull/6612) (draft) |
| 15 | [#37](https://github.com/SherlockNoMad/torchtitan/pull/37) | `moe_unpermute_and_unpad` | `common/moe/token_dispatcher.py` TorchAO `_unpermute` | 4.3% DeepSeek V3 671B NVFP4, TorchAO dispatcher | same recipes as [#36](https://github.com/SherlockNoMad/torchtitan/pull/36) | none |
| 16 | [#12](https://github.com/SherlockNoMad/torchtitan/pull/12) | `inkling2_rms_norm` | `inkling2/model.py` `_rms_norm` | 4.0% Inkling 2 2-mini | 3.0 to 4.0% 2-mini; 2.3 to 2.4% 2-small | none |
| 17 | [#28](https://github.com/SherlockNoMad/torchtitan/pull/28) | `nvfp4_grouped_mm` | `quantization/nvfp4/experts.py` `_nvfp4_grouped_mm` | 3.9% DeepSeek V3 671B NVFP4, first stage | measured on the TorchAO dispatcher, not the recipe's HybridEP | Dist-MoE NVFP4 PRs ([#5861](https://github.com/pytorch/torchtitan/pull/5861), [#6194](https://github.com/pytorch/torchtitan/pull/6194), [#6456](https://github.com/pytorch/torchtitan/pull/6456)) touch nearby code |
| 18 | [#32](https://github.com/SherlockNoMad/torchtitan/pull/32) | `scatter_vision_embeds` | `common/multimodal.py` `scatter_vision_embeds` | 3.8% Qwen3.6-35B packed multimodal | an eager `index_copy` gets 99.6% of it (see below) | [#6570](https://github.com/pytorch/torchtitan/pull/6570), [#6217](https://github.com/pytorch/torchtitan/pull/6217) (eager rewrites); [#6697](https://github.com/pytorch/torchtitan/pull/6697) |
| 19 | [#23](https://github.com/SherlockNoMad/torchtitan/pull/23) | `gpt_oss_expand_grouped_bias` | `gpt_oss/moe.py` `GptOssGroupedLinear._expand_grouped_bias` | 3.4% gpt-oss-120b | 1.8% at balanced routing, more when skewed; nearly all backward | [#6790](https://github.com/pytorch/torchtitan/pull/6790) (open, fixes issue [#6747](https://github.com/pytorch/torchtitan/issues/6747)); [#5192](https://github.com/pytorch/torchtitan/pull/5192) (draft) |
| 20 | [#15](https://github.com/SherlockNoMad/torchtitan/pull/15) | `deepseek_v4_partial_rope` | `deepseek_v4/attention.py` partial RoPE on q and kv | 3.1% DeepSeek V4 pro over production (3.6% over eager) | 1.3% TP 8; 1.8% V4 flash | [#5197](https://github.com/pytorch/torchtitan/pull/5197) (draft) |
| 21 | [#16](https://github.com/SherlockNoMad/torchtitan/pull/16) | `deepseek_v4_inverse_partial_rope` | `deepseek_v4/attention.py` inverse partial RoPE | 3.1% DeepSeek V4 pro over production (3.5% over eager) | 1.3% TP 8; 1.8% V4 flash | [#5197](https://github.com/pytorch/torchtitan/pull/5197) (draft) |
| 22 | [#14](https://github.com/SherlockNoMad/torchtitan/pull/14) | `deepseek_v4_q_rms_rescale` | `deepseek_v4/attention.py` query RMS rescale | 3.0% DeepSeek V4 pro | 1.3% TP 8; 1.7% V4 flash | [#5197](https://github.com/pytorch/torchtitan/pull/5197) (draft) |
| 23 | [#11](https://github.com/SherlockNoMad/torchtitan/pull/11) | `inkling2_l2_clip` | `inkling2/attention.py` `_clip` | 3.0% Inkling 2 2-mini | 2.0% 2-small | [#6748](https://github.com/pytorch/torchtitan/pull/6748) edits the same file |
| 24 | [#29](https://github.com/SherlockNoMad/torchtitan/pull/29) | `flux_gated_residual` | `flux/layers.py` `_gated_residual` | 2.8% Flux dev BF16 | 1.7% BF16 / 2.7% MXFP8 at idle timings | [#6612](https://github.com/pytorch/torchtitan/pull/6612) (draft) |
| 25 | [#13](https://github.com/SherlockNoMad/torchtitan/pull/13) | `deepseek_v4_hc_pre_reduce` | `deepseek_v4/mhc.py` HC branch reduction | 2.3% DeepSeek V4 pro | 1.0% TP 8; 1.5% V4 flash | [#5195](https://github.com/pytorch/torchtitan/pull/5195) (draft) |
| 26 | [#35](https://github.com/SherlockNoMad/torchtitan/pull/35) | `sparse_indexer_topk_scores` | `deepseek_v4/compressor.py` selected-key scores | 2.0% DeepSeek V4 pro TP 8, outside the compiled region | 1.5% Kimi K3.1 at TP 2; 0.3 to 0.8% FSDP-only; 1.2 to 7.3% against eager | [#6791](https://github.com/pytorch/torchtitan/pull/6791) (open) |
| 27 | [#20](https://github.com/SherlockNoMad/torchtitan/pull/20) | `mxfp8_linear_quantize_1x32` | `quantization/mxfp8/linear.py` `_quantize_mxfp8_1x32` | 1.85% DeepSeek V3 671B MXFP8, first stage | 1.53% last stage; 1.37% Flux MXFP8; 1.14% Llama 3 8B MXFP8; 0.84% Kimi K3 | [#4964](https://github.com/pytorch/torchtitan/pull/4964) (open): PyTorch `F.quantize_tensor`; [#5265](https://github.com/pytorch/torchtitan/pull/5265) (draft); [#5334](https://github.com/pytorch/torchtitan/pull/5334); [#6335](https://github.com/pytorch/torchtitan/pull/6335) (draft) |
| 28 | [#10](https://github.com/SherlockNoMad/torchtitan/pull/10) | `deepseek_v4_hc_pre_mixes` | `deepseek_v4/mhc.py` HC mixing projection | 1.8% DeepSeek V4 pro | 0.76% TP 8; 1.3% V4 flash | [#5198](https://github.com/pytorch/torchtitan/pull/5198) (bf16 GEMM), [#5195](https://github.com/pytorch/torchtitan/pull/5195) (drafts) |
| 29 | [#34](https://github.com/SherlockNoMad/torchtitan/pull/34) | `deepseek_v4_compressor_pool` | `deepseek_v4/compressor.py` pooling | 1.7% DeepSeek V4 pro TP 8 | 1.9% over eager; 0.6% FSDP-only | [#5200](https://github.com/pytorch/torchtitan/pull/5200) (draft): `Compressor._pool`; [#5198](https://github.com/pytorch/torchtitan/pull/5198) (draft) |
| 30 | [#6](https://github.com/SherlockNoMad/torchtitan/pull/6) | `deepseek_v3_group_limited_topk` | `deepseek_v3/moe.py` group-limited expert selection | 1.7% DeepSeek V3 671B, last stage | 1.2 to 1.7% last stage; 0.8 to 1.2% first stage | [#5551](https://github.com/pytorch/torchtitan/pull/5551) (open): fused router; [#5343](https://github.com/pytorch/torchtitan/pull/5343) (draft) |
| 31 | [#19](https://github.com/SherlockNoMad/torchtitan/pull/19) | `inkling2_message_combine` | `inkling2/model.py` `_combine_message` | 1.6% Inkling 2 2-mini | 1.2 to 1.6% | none |
| 32 | [#24](https://github.com/SherlockNoMad/torchtitan/pull/24) | `inkling2_dynamic_convolution` | `inkling2/attention.py` `_local_dynamic_convolution` | 1.4% Inkling 2 2-mini | 1.1 to 1.4%; 0.7% 2-small | [#6748](https://github.com/pytorch/torchtitan/pull/6748) (open) |
| 33 | [#22](https://github.com/SherlockNoMad/torchtitan/pull/22) | `gpt_oss_attention_sink_rescale` | `gpt_oss/model.py` attention sink rescale | 1.2% gpt-oss-120b | the same on an idle GPU (19.3 vs 19.1 ms) | [#6598](https://github.com/pytorch/torchtitan/pull/6598) (open, approved): `local_compile` on the same function |
| 34 | [#5](https://github.com/SherlockNoMad/torchtitan/pull/5) | `qwen3_8_flash_next_qsa_select_blocks` | `qwen3_8_flash_next/attention.py` `QSAIndexer._select_blocks` | 1.11% Qwen4-35B-A3B | 0.50 to 0.72% Qwen3.8 Flash-Next; borderline | [#6613](https://github.com/pytorch/torchtitan/pull/6613), [#6614](https://github.com/pytorch/torchtitan/pull/6614) (drafts); [#6614](https://github.com/pytorch/torchtitan/pull/6614) would halve it |
| 35 | [#31](https://github.com/SherlockNoMad/torchtitan/pull/31) | `moe_router_topk` | `common/moe/moe.py` `_topk_experts` | 1.00% Qwen3.6-35B, FSDP 8 x EP 8 varlen | 0.7 to 1.0% bracket; 0.3 to 0.8% on other MoE models; borderline | [#5343](https://github.com/pytorch/torchtitan/pull/5343), [#6351](https://github.com/pytorch/torchtitan/pull/6351) (drafts); [#5551](https://github.com/pytorch/torchtitan/pull/5551) |

Notes:

- **Who runs these.** [#21](https://github.com/SherlockNoMad/torchtitan/pull/21), [#32](https://github.com/SherlockNoMad/torchtitan/pull/32) and [#33](https://github.com/SherlockNoMad/torchtitan/pull/33) matter only with packed multimodal batches:
  the Qwen3.5-family multimodal test recipes (e.g. `qwen36_35b_a3b`) put one
  image-text sample in each microbatch. [#36](https://github.com/SherlockNoMad/torchtitan/pull/36) and [#37](https://github.com/SherlockNoMad/torchtitan/pull/37) run only on the TorchAO dispatcher, which no shipped
  production recipe uses. [#5](https://github.com/SherlockNoMad/torchtitan/pull/5) is above 1% only on the Qwen4 recipe.
- **Files shared by several PRs.** The Flux PRs ([#25](https://github.com/SherlockNoMad/torchtitan/pull/25), [#26](https://github.com/SherlockNoMad/torchtitan/pull/26), [#27](https://github.com/SherlockNoMad/torchtitan/pull/27), [#29](https://github.com/SherlockNoMad/torchtitan/pull/29), [#30](https://github.com/SherlockNoMad/torchtitan/pull/30)) all edit
  `flux/layers.py`. The Inkling 2 PRs edit `attention.py` ([#9](https://github.com/SherlockNoMad/torchtitan/pull/9), [#11](https://github.com/SherlockNoMad/torchtitan/pull/11), [#24](https://github.com/SherlockNoMad/torchtitan/pull/24)) and
  `model.py` ([#12](https://github.com/SherlockNoMad/torchtitan/pull/12), [#18](https://github.com/SherlockNoMad/torchtitan/pull/18), [#19](https://github.com/SherlockNoMad/torchtitan/pull/19)). The DeepSeek V4 PRs edit `mhc.py` ([#7](https://github.com/SherlockNoMad/torchtitan/pull/7), [#8](https://github.com/SherlockNoMad/torchtitan/pull/8), [#10](https://github.com/SherlockNoMad/torchtitan/pull/10), [#13](https://github.com/SherlockNoMad/torchtitan/pull/13)),
  `attention.py` ([#14](https://github.com/SherlockNoMad/torchtitan/pull/14), [#15](https://github.com/SherlockNoMad/torchtitan/pull/15), [#16](https://github.com/SherlockNoMad/torchtitan/pull/16)) and `compressor.py` ([#17](https://github.com/SherlockNoMad/torchtitan/pull/17), [#34](https://github.com/SherlockNoMad/torchtitan/pull/34), [#35](https://github.com/SherlockNoMad/torchtitan/pull/35)). The MoE PRs
  edit `token_dispatcher.py` ([#2](https://github.com/SherlockNoMad/torchtitan/pull/2), [#4](https://github.com/SherlockNoMad/torchtitan/pull/4), [#36](https://github.com/SherlockNoMad/torchtitan/pull/36), [#37](https://github.com/SherlockNoMad/torchtitan/pull/37)). Landing several needs small
  rebases.

## Caveats for kernel authors

- **spmd_types and opaque kernels.** Under spmd typechecking, an opaque custom-op
  kernel at a point outside an `spmd.local_map` fails with
  `SpmdTypeError: No valid sharding strategy`. Kernels written as plain ATen ops
  pass, and so do points inside a `local_map` ([#9](https://github.com/SherlockNoMad/torchtitan/pull/9), [#24](https://github.com/SherlockNoMad/torchtitan/pull/24)). Most points
  above, and [#1](https://github.com/SherlockNoMad/torchtitan/pull/1)'s `qwen3_5_attn_output_gate`, sit outside one: an opaque
  kernel for them needs a sharding strategy, or the point a `local_map`.
- **An eager rewrite gets most of some gains without a kernel.** [#32](https://github.com/SherlockNoMad/torchtitan/pull/32): one
  `index_copy` instead of the per-image slice loop recovers 99.6% of its gap
  (upstream [#6570](https://github.com/pytorch/torchtitan/pull/6570) / [#6217](https://github.com/pytorch/torchtitan/pull/6217)). [#36](https://github.com/SherlockNoMad/torchtitan/pull/36) and [#37](https://github.com/SherlockNoMad/torchtitan/pull/37): the backward of the
  padded gather is a gather by the inverse map, not an accumulating `index_put`.
- **Overlapping upstream PRs.** Most points overlap an upstream PR that compiles
  the same lines (table above). A `@local_compile` region and a `@kernel_override`
  point can sit on the same function; each PR description says how its pair
  composes.

## Findings that are not override points

| finding | capture | share | where the fix belongs |
| --- | --- | --- | --- |
| The Qwen3.5-family multimodal test recipes put one image-text sample in a 262K-token microbatch: 99.85% padding | `qwen3_6_35b_a3b__mm_unpacked_as_shipped` | flex attention over padding is 86% of the step | recipe: sample packing |
| Muse Spark at 192K: compiled `create_block_mask` kernels take 305 ms outside the recorded step; 236 ms of it builds full-sequence 196,608 x 196,608 masks that `AllGatherKVFlex` re-derives per rank (45 ms at 96K) | `muse_spark_816b_a42b__dist_moe_spmd_512` (CP 8) | ~10% | `cp_attention.py` and the `create_attention_mask` callers |
| The Muse Spark LoRA SFT recipe sets `local_compile.regions = ["loss"]`, so residual, RMSNorm and attention qk/output glue run eager | `muse_spark_816b_a42b__ultradata_lora_cp16_128k` | ~7% | recipe: re-enable the regions |
| Kimi K2.5 enables only `score_scale`, and the DeepSeek V3 NVFP4 recipe only `loss`, so SwiGLU runs eager | `kimi_k2_7_*`, `deepseek_v3__671b_nvfp4_ffn_mxfp8_attn` | 3.8 to 4.6% | recipe: enable the region or the existing `fused_swiglu` override |
| Kimi K3 long context: the Ulysses MLA `_varlen_attn_backward` runs 6.2x its forward at 256K (13.2 s vs 2.1 s), 3.5x at 1M (93.8 s vs 26.8 s) | `kimi_k3__512_256k`, `kimi_k3__512_1m` | attention is 51 to 81% of these steps | attention kernel |
| Attention Gym `compose_conv_histories` backward (context-parallel GDN conv history) indexes a 25-row tensor with repeated indices | `qwen3_5_27b__cp4_allgather_kv` | 2.1% (2.4% with the rest of the conv history) | Attention Gym: `F.embedding` gave a bitwise-identical result, 5.8 -> 0.19 ms per call; the CP KDA path uses the same function |
| PyTorch `native_layer_norm_backward`: the gamma/beta gradient path takes ~10 ms per call at [~800K, 1152] against a roofline under 1 ms | `qwen3_6_35b_a3b__mm_packed_flex_tp2_ep8` (ViT) | ~0.55 s of [#33](https://github.com/SherlockNoMad/torchtitan/pull/33)'s 0.76 s gap | PyTorch (no issue filed yet) |
| Inkling 2 mini at EP 1: autograd adds and casts the FP32 expert-weight gradients of the shared loop layers across its 3 passes (`GroupedLinear`) | `inkling2__2_mini_ep1` | 5.6% (below 1% at EP 16) | model code, EP 1 only |
| torchao NVFP4 grouped backward runs `grad_weight[group_sizes == 0] = 0`, a `masked_fill_` over the whole weight gradient, every call | `deepseek_v3__671b_nvfp4_ffn_mxfp8_attn` | 1.5% (18.7 ms) | torchao |
| spmd_types' uneven all-to-all copies through a `torch.cat` | `qwen3_8_flash_next_125b_a6b__a2a`, DeepSeek V3 NVFP4 | ~1.0% | spmd_types |
| `_FusedMLAKV` (recipe override) backward runs 12.1 ms against a 4.8 ms roofline; Kimi's attention-residual Triton override is 2.1% | `deepseek_v3__671b_dist_moe_mxfp8_pp_last`, `kimi_k3__512_4k_pp_last` | 1.1%, 2.1% | tune the existing kernels |

## Looked at and not proposed

- **Under 1%.** All-to-all `_permute` (0.96% DeepSeek V3 last stage, 0.40% first
  stage) and `_unpermute` (~0.1%). Flux VAE GroupNorm + swish: 0.9% / 1.4% in the
  captures but 0.3 to 0.7% on an idle GPU (the capture had inflated those kernels
  ~2.5x).
- **Inside a default `local_compile` region.** The gap of these functions is large in
  eager but production compiles them, so they are candidates for region kernels in
  torchtitan_kernels, not new override points. Eager gain across captures:

  | function | eager gain | captures |
  | --- | --- | ---: |
  | `common/activation.py` `ClampedSwiGLU._activation_fn` | 10.3 to 22.7% | 6 |
  | `common/activation.py` `SwiGLU._activation_fn` | 1.9 to 14.4% | 28 |
  | `common/activation.py` `SiTUGLU._activation_fn` | 1.6 to 13.4% | 12 |
  | `components/loss.py` `CrossEntropyLoss.__call__` | 1.8 to 10.2% | 14 |
  | `common/rope.py` `CosSinRoPE.apply_rotary_emb` | 4.0 to 9.1% | 10 |
  | `common/attention/gdn.py` `_split_grouped_in_proj` | 2.0 to 4.0% | 7 |
  | `common/rope.py` `ComplexRoPE.apply_rotary_emb` | 1.4 to 3.5% | 5 |
  | `qwen3_8_flash_next/gdn.py` `SplitInProjGDN._split_projections` | 1.1 to 1.7% | 4 |

- **Out of scope.** FSDP2 work, GEMMs and attention kernels.

## Coverage

Each capture is rank 0 of the logical world, or the stage the layout names. The
last six columns are shares of GPU busy time. Outside graph is kernel time that
no recorded op issued, such as the optimizer step. On Muse Spark it also holds
the Dist-MoE kernels (see [Tooling](#tooling)) and, at 192K, 305 ms of
`create_block_mask`. Capture names are identifiers only; the captures are not
checked in.

| model | capture | layout | GPU busy (ms) | GEMM % | attention % | fused MoE % | glue % | collective % | outside graph % |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V3 671B | `deepseek_v3_671b_pp_last` | PP 4 x FSDP 128 x EP 64 (last stage) | 633 | 35 | 41 | 6 | 12 | 4 | 2 |
| DeepSeek V3 671B | `deepseek_v3_671b` | PP 4 x FSDP 128 x EP 64 (first stage) | 796 | 31 | 51 | 4 | 9 | 4 | 1 |
| DeepSeek V3 671B | `deepseek_v3__671b_a2a_pp_last` | PP 4 x FSDP 128 x EP 64 (last stage) | 1,951 | 48 | 5 | 0 | 42 | 4 | 1 |
| DeepSeek V3 671B | `deepseek_v3__671b_a2a` | PP 4 x FSDP 128 x EP 64 (first stage) | 1,450 | 43 | 6 | 0 | 45 | 5 | 1 |
| DeepSeek V3 671B | `deepseek_v3__671b_dist_moe_mxfp8_pp_last` | PP 4 x FSDP 64 x EP 64 (last stage) | 680 | 18 | 46 | 7 | 19 | 2 | 7 |
| DeepSeek V3 671B | `deepseek_v3__671b_dist_moe_mxfp8` | PP 4 x FSDP 64 x EP 64 (first stage) | 579 | 23 | 43 | 7 | 19 | 3 | 4 |
| DeepSeek V3 671B | `deepseek_v3__671b_nvfp4_ffn_mxfp8_attn` | PP 4 x FSDP 128 x EP 64 (first stage) | 1,262 | 16 | 7 | 0 | 71 | 6 | 1 |
| DeepSeek V3 debug | `dsv3_debug` | FSDP 2 x EP 2 | 7 | 10 | 28 | 11 | 40 | 5 | 5 |
| DeepSeek V4 flash | `deepseek_v4__flash_fsdp256` | FSDP 256 | 4,389 | 20 | 2 | 0 | 38 | 38 | 3 |
| DeepSeek V4 pro | `deepseek_v4__pro_tp8_ep64` | FSDP 64 x TP 8 x EP 64 | 2,182 | 25 | 6 | 0 | 50 | 15 | 3 |
| DeepSeek V4 pro | `deepseek_v4_deepseek_v4_pro` | FSDP 512 x EP 64 | 6,869 | 22 | 3 | 0 | 58 | 10 | 5 |
| Flux dev | `flux__flux_dev_mxfp8` | FSDP 8 | 1,824 | 22 | 3 | 0 | 70 | 3 | 1 |
| Flux dev | `flux__flux_dev` | FSDP 8 | 2,945 | 42 | 3 | 0 | 50 | 5 | 1 |
| gpt-oss 120B | `gpt_oss_120b` | FSDP 64 x EP 16 | 1,568 | 34 | 3 | 0 | 55 | 5 | 1 |
| gpt-oss 120B | `gpt_oss__120b_flex_cp2` | FSDP 32 x CP 2 x EP 16 | 1,466 | 22 | 32 | 0 | 40 | 5 | 1 |
| gpt-oss 120B | `gpt_oss__120b_flex` | FSDP 64 x EP 16 | 1,471 | 29 | 12 | 0 | 52 | 5 | 1 |
| gpt-oss 120B | `gpt_oss__120b_pp2_first` | PP 2 x FSDP 32 x EP 16 (first stage) | 1,549 | 34 | 3 | 0 | 58 | 3 | 1 |
| gpt-oss 120B | `gpt_oss__120b_pp2_last` | PP 2 x FSDP 32 x EP 16 (last stage) | 1,272 | 33 | 4 | 0 | 59 | 3 | 1 |
| gpt-oss 120B | `gpt_oss__120b_tp2_ep16` | FSDP 32 x TP 2 x EP 16 | 625 | 26 | 4 | 0 | 57 | 11 | 2 |
| gpt-oss debug | `gptoss_flex_debug` | 1 GPU | 88 | 5 | 27 | 0 | 67 | 0 | 1 |
| Inkling 2 mini | `inkling2__2_mini_ep16` | FSDP 64 x EP 16 | 2,247 | 13 | 8 | 0 | 77 | 2 | 0 |
| Inkling 2 mini | `inkling2__2_mini_ep1` | FSDP 64 | 3,030 | 17 | 9 | 0 | 69 | 6 | 0 |
| Inkling 2 small | `inkling2_2_small` | FSDP 256 x EP 64 | 5,775 | 20 | 9 | 0 | 67 | 3 | 0 |
| Kimi K2.5 | `kimi_k2_7__k2_5_ep8` | FSDP 512 x EP 8 | 9,133 | 36 | 9 | 0 | 35 | 19 | 2 |
| Kimi K2.5 | `kimi_k2_7_kimi_k2_5_pp_last` | PP 4 x FSDP 128 x EP 64 (last stage) | 6,162 | 41 | 13 | 0 | 39 | 4 | 2 |
| Kimi K2.5 | `kimi_k2_7_kimi_k2_5` | PP 4 x FSDP 128 x EP 64 (first stage) | 6,168 | 40 | 14 | 0 | 39 | 4 | 2 |
| Kimi K3 (MXFP8 Dist-MoE) | `kimi_k3__256_16k` | PP 8 x FSDP 8 x CP 4 x EP 32 (first stage) | 3,791 | 13 | 10 | 24 | 27 | 1 | 18 |
| Kimi K3 (MXFP8 Dist-MoE) | `kimi_k3__512_1m` | FSDP 16 x CP 32 x EP 64 | 161,064 | 5 | 81 | 8 | 5 | 1 | 1 |
| Kimi K3 (MXFP8 Dist-MoE) | `kimi_k3__512_256k` | FSDP 32 x CP 16 x EP 64 | 32,899 | 9 | 51 | 19 | 13 | 5 | 4 |
| Kimi K3 (MXFP8 Dist-MoE) | `kimi_k3__512_4k_pp_last` | PP 4 x FSDP 128 x EP 64 (last stage) | 3,563 | 13 | 9 | 33 | 26 | 3 | 10 |
| Kimi K3 (MXFP8 Dist-MoE) | `kimi_k3__512_4k` | PP 4 x FSDP 128 x EP 64 (first stage) | 4,478 | 13 | 8 | 31 | 23 | 3 | 17 |
| Kimi K3 (MXFP8 Dist-MoE) | `kimi_k3__512_64k` | PP 8 x FSDP 8 x CP 8 x EP 64 (first stage) | 7,165 | 15 | 20 | 25 | 27 | 1 | 6 |
| Kimi K3.1 pro | `kimi_k3_1__pro_16k` | FSDP 512 x EP 64 | 39,493 | 31 | 7 | 0 | 57 | 5 | 1 |
| Kimi K3.1 pro | `kimi_k3_1__pro_tp2_pp4` | PP 4 x FSDP 64 x TP 2 x EP 64 (first stage) | 4,908 | 25 | 6 | 0 | 51 | 4 | 15 |
| Kimi K3.1 pro | `kimi_k3_1_kimi_k3_1_pro_pp_last` | PP 4 x FSDP 128 x EP 64 (last stage) | 8,816 | 26 | 7 | 0 | 60 | 2 | 4 |
| Kimi K3.1 pro | `kimi_k3_1_kimi_k3_1_pro` | PP 4 x FSDP 128 x EP 64 (first stage) | 7,026 | 29 | 6 | 0 | 56 | 3 | 5 |
| Llama 3 405B | `llama3_405b` | FSDP 64 x TP 8 | 52,400 | 68 | 22 | 0 | 7 | 4 | 0 |
| Llama 3 405B | `llama3__405b_pp8_tp8_last` | PP 8 x FSDP 8 x TP 8 (last stage) | 93,988 | 70 | 21 | 0 | 7 | 2 | 0 |
| Llama 3 405B | `llama3__405b_tp8_cp4_flex` | FSDP 16 x CP 4 x TP 8 | 17,791 | 79 | 8 | 0 | 7 | 9 | 0 |
| Llama 3 8B | `llama3__8b_mxfp8` | FSDP 8 | 639 | 34 | 18 | 0 | 38 | 8 | 1 |
| Llama 3 8B | `llama3__8b` | FSDP 8 | 799 | 52 | 14 | 0 | 25 | 7 | 1 |
| Llama 3 debug | `llama3_debug_fsdp4` | FSDP 4 | 6 | 16 | 27 | 0 | 53 | 4 | 2 |
| Llama 3 debug | `llama3_debug` | 1 GPU | 6 | 15 | 28 | 0 | 53 | 0 | 2 |
| Muse Glimmer 1.5 30B | `muse_glimmer1_5_30b` | FSDP 64 | 4,147 | 70 | 4 | 0 | 20 | 8 | 0 |
| Muse Glimmer 30B | `muse_glimmer_30b__allgather_cp8` | FSDP 8 x CP 8 | 581 | 41 | 8 | 0 | 14 | 35 | 1 |
| Muse Glimmer 30B | `muse_glimmer_30b__ulysses_cp2` | FSDP 32 x CP 2 | 1,599 | 58 | 11 | 0 | 18 | 13 | 0 |
| Muse Glimmer 30B | `muse_glimmer_30b__ulysses_varlen_cp2` | FSDP 32 x CP 2 | 1,470 | 63 | 3 | 0 | 19 | 14 | 0 |
| Muse Glimmer 30B | `muse_glimmer_30b` | FSDP 64 | 4,055 | 71 | 3 | 0 | 20 | 8 | 0 |
| Muse Spark 816B-A42B | `muse_spark_816b_a42b__base` | FSDP 16 x TP 8 x EP 32 | 1,841 | 41 | 11 | 0 | 34 | 11 | 2 |
| Muse Spark 816B-A42B | `muse_spark_816b_a42b__dist_moe_spmd_256` | FSDP 16 x CP 4 x TP 4 x EP 64 | 2,412 | 23 | 11 | 0 | 25 | 9 | 33 |
| Muse Spark 816B-A42B | `muse_spark_816b_a42b__dist_moe_spmd_512` | FSDP 16 x CP 8 x TP 4 x EP 64 | 3,087 | 22 | 11 | 0 | 22 | 10 | 36 |
| Muse Spark 816B-A42B | `muse_spark_816b_a42b__ultradata_lora_cp16_128k` | CP 16 x EP 16 | 4,106 | 15 | 23 | 0 | 19 | 2 | 41 |
| Muse Spark 816B-A42B | `muse_spark_816b_a42b` | FSDP 8 x CP 8 x EP 64 | 3,165 | 9 | 3 | 0 | 12 | 4 | 71 |
| Qwen3 14B | `qwen3__14b` | FSDP 8 | 32,251 | 53 | 25 | 0 | 22 | 1 | 0 |
| Qwen3 235B-A22B | `qwen3_235b_a22b` | FSDP 64 x EP 8 | 58,727 | 33 | 22 | 0 | 41 | 4 | 0 |
| Qwen3 235B-A22B | `qwen3__235b_a22b_dist_moe_ep32` | FSDP 64 x EP 32 | 24,498 | 4 | 15 | 75 | 6 | 1 | 0 |
| Qwen3 235B-A22B | `qwen3__235b_a22b_tp4_cp2_ep16_flex` | FSDP 16 x CP 2 x TP 4 x EP 16 | 4,213 | 30 | 19 | 0 | 44 | 7 | 1 |
| Qwen3.5 27B | `qwen3_5_27b__cp4_allgather_kv` | FSDP 2 x CP 4 x TP 4 | 20,417 | 44 | 19 | 0 | 30 | 3 | 4 |
| Qwen3.5 397B-A17B | `qwen3_5_397b_a17b` | FSDP 64 x TP 2 x EP 64 | 47,281 | 30 | 15 | 0 | 49 | 5 | 0 |
| Qwen3.5 9B | `qwen3_5_9b__varlen_fsdp8` | FSDP 8 | 33,690 | 56 | 6 | 0 | 38 | 0 | 0 |
| Qwen3.5 debug | `qwen35_debug_fsdp2` | FSDP 2 | 15 | 15 | 13 | 0 | 63 | 6 | 4 |
| Qwen3.6 27B | `qwen3_6_27b__mm_packed_flex_tp4` | FSDP 8 x TP 4 | 28,029 | 51 | 6 | 0 | 40 | 3 | 0 |
| Qwen3.6 35B-A3B | `qwen3_6_35b_a3b__dist_moe_tp2_ep8` | FSDP 4 x TP 2 x EP 8 | 9,281 | 13 | 26 | 25 | 34 | 1 | 0 |
| Qwen3.6 35B-A3B | `qwen3_6_35b_a3b__mm_packed_flex_tp2_ep8` | FSDP 4 x TP 2 x EP 8 | 14,052 | 20 | 9 | 0 | 66 | 4 | 0 |
| Qwen3.6 35B-A3B | `qwen3_6_35b_a3b__mm_unpacked_as_shipped` | FSDP 4 x TP 2 x EP 8 | 188,427 | 3 | 86 | 0 | 10 | 1 | 0 |
| Qwen3.6 35B-A3B | `qwen3_6_35b_a3b__varlen_fsdp8_ep8` | FSDP 8 x EP 8 | 17,338 | 23 | 8 | 0 | 65 | 4 | 0 |
| Qwen3.6 35B-A3B | `qwen3_6_35b_a3b` | FSDP 4 x TP 2 x EP 8 | 12,735 | 19 | 18 | 0 | 57 | 4 | 0 |
| Qwen3.8 2.4T-A95B | `qwen3_8_2_4t_a95b` | FSDP 256 x TP 4 x EP 64 | 78,437 | 49 | 4 | 0 | 41 | 5 | 0 |
| Qwen3.8 Flash-Next 125B-A6B | `qwen3_8_flash_next_125b_a6b__a2a` | FSDP 16 x EP 16 | 3,991 | 19 | 12 | 0 | 54 | 3 | 11 |
| Qwen3.8 Flash-Next 125B-A6B | `qwen3_8_flash_next_125b_a6b__mm_dist_moe` | FSDP 16 x EP 16 | 2,910 | 16 | 8 | 18 | 44 | 1 | 12 |
| Qwen3.8 Flash-Next 125B-A6B | `qwen3_8_flash_next_125b_a6b_text` | FSDP 16 x EP 16 | 2,732 | 14 | 14 | 19 | 39 | 1 | 13 |
| Qwen4 35B-A3B | `qwen4_35b_a3b` | FSDP 4 x EP 4 | 3,108 | 16 | 14 | 10 | 46 | 1 | 13 |

Not captured:

- DeepSeek V4 with pipeline parallelism: the fake process group rejects it.
- DeepEP and HybridEP dispatchers: they need real communication. The all-to-all
  or TorchAO dispatcher stood in where a PR says so ([#28](https://github.com/SherlockNoMad/torchtitan/pull/28), [#36](https://github.com/SherlockNoMad/torchtitan/pull/36), [#37](https://github.com/SherlockNoMad/torchtitan/pull/37)).
- Kimi K3.1 with CP: unsupported; the `kimi_k3_1__pro_64k` capture did not
  complete.
- gpt-oss 20B and `flux_schnell`: the same code as the captured gpt-oss 120B and
  `flux_dev`.

## Tooling

These numbers come from `eager_fusion_finder` and GraphTrainer's `fusion_finder`
scripts ([#3](https://github.com/SherlockNoMad/torchtitan/pull/3)), which behave as follows:

- **Region formation** groups instances by a WL signature without building lift
  patterns (`find_regions(patterns=False)`), so each capture maps in 5 to 60 s.
- **Categories**: Attention Gym and FA4 (Flex-Flash) kernels are attention;
  `aten._scaled_addmm_` (MXFP8's in-place weight-gradient GEMM), the in-place addmm
  variants and convolutions are GEMM.
- **Pipeline stages**: the capture runs on `LOCAL_RANK` 0, so any stage
  (`FAKE_PP_RANK`) can be captured; `node_table.py` reads the one
  `rank*_trace.json` file.
- **Issuers**: collectives and hooks that `torch.distributed` issues are infra, a
  region boundary, not model glue.

Known limitations:

- Muse Spark's Dist-MoE custom ops run below the dispatch mode, so their kernels
  are outside-graph time that no model function is charged for: 0.7 s, 0.8 s and
  1.6 s per step in the `spmd_256`, `spmd_512` and LoRA SFT captures.
- `override_candidates.py --lines` cannot size lines of an
  `autograd.Function.backward` (it attributes backward ops to the forward op that
  created them); [#20](https://github.com/SherlockNoMad/torchtitan/pull/20) used a wrapper that selects by the ops' own stack.
- A fake pipeline receive leaves its buffer unwritten. The PP captures here fill
  each receive buffer with N(0, 0.02) outside the dispatch mode, so step 1 stays
  finite.

## Extending the sweep

Follow [SKILL.md](../SKILL.md). The captures are not checked in; each PR
description names its capture's recipe and layout. For a new candidate:

1. Size it with `override_candidates.py $OUT --function <file>:<qualname>`, plus
   `--lines` for a helper you would extract.
2. Check the tables above, `recipe_local_compile.json`, and in-flight PRs that
   touch the function.
3. Re-time the function alone on an idle GPU to bracket the gain.
4. Declare it with `@kernel_override` on a free function with explicit tensor
   arguments. Keep activation-remat and `spmd.local_map` annotations outside the
   decorated function, and prove loss and grad_norm bitwise identical with
   `scripts/loss_compare.py`.
