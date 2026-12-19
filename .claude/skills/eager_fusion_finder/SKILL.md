---
name: eager_fusion_finder
description: Profile one eager Trainer step with every ATen op labelled, attribute each GPU kernel to its op, group the memory-bound glue (norms, casts, RoPE, gates, routing, residual adds) into fusion regions, rank them by time above their HBM roofline, and map each region to the model function a `@kernel_override` would replace, with an estimated end-to-end gain. Use when asked which eager model code is worth a fused kernel, where to put `@kernel_override` (or `@local_compile`) boundaries, or how much a fusion would save.
---

# Finding `@kernel_override` candidates in an eager step

The GraphTrainer `fusion_finder` skill
(`torchtitan/experiments/graph_trainer/.claude/skills/fusion_finder/`) finds fusion
regions in a traced FX graph. This skill gives the eager `Trainer` the same graph:
`eager_capture.py` records the profiled step op by op, in the format the fusion
finder's `node_table.py` and `regions.py` read, and `override_candidates.py` maps
each region back to Python: the function whose `@kernel_override` would replace it.

Terms (the fusion finder's, plus):
- **Glue, region, instance, ideal time, gap:** as in the fusion finder skill.
- **Candidate:** a repo function and the region instances it issues. A
  `@kernel_override` replaces a function forward and backward, so a forward region
  and the backward region of the same code land on the same candidate.
- **Gain:** the candidate's gap (measured kernel time minus ideal time, summed over
  its instances in the step) over the step's GPU busy time. GPU busy time
  approximates the step time once the step is replayed as an accelerator graph, so
  this is the most a kernel at the HBM roofline saves end to end; `@80%` assumes the
  kernel reaches 80% of the roofline.

## Workflow

From the repo root:

```bash
SKILL=.claude/skills/eager_fusion_finder/scripts
FF=torchtitan/experiments/graph_trainer/.claude/skills/fusion_finder/scripts
OUT=outputs/eager_fusion_finder/<model>
```

**1. Recipe.** Write `$OUT/ff_recipe.py`: the model's verified recipe at the size
of interest, changing only what one GPU and the capture need:

```python
from eager_capture import configure_capture
from torchtitan_recipes.models.deepseek_v3 import deepseek_v3_671b_dist_moe_bf16

OUT = "outputs/eager_fusion_finder/dsv3_671b"


def capture():
    config = deepseek_v3_671b_dist_moe_bf16()
    config.training.num_tokens_per_train_step = -1  # one microbatch per step
    # Under the fake process group every EP peer sends this rank's tokens.
    config.dist_moe_runtime.scratch_capacity_factor = 64  # the EP degree
    return configure_capture(config, OUT)
```

`configure_capture` subclasses the recipe's trainer class (verified with
`Trainer` and `FluxTrainer`). It profiles step 5 into `$OUT/profile/`, turns accelerator graphs off (replay hides
the labels), and clears `model.local_compile.regions` so that the glue of today's
compiled regions shows too (the recipe's list goes to `recipe_local_compile.json`).

**2. Capture.** A large model runs rank 0 of its world on one GPU with the fake
process group (`fake_distributed_backend` skill); `NGPU` is the world size. With
pipeline parallelism, `FAKE_PP_RANK` picks the stage: capture the first and the
last, each into its own `$OUT`. The capture runs on the launch's first process
(`LOCAL_RANK` 0), whatever its global rank.

```bash
PYTHONPATH=$SKILL:$FF:$OUT:. NGPU=64 LOCAL_RANK=0 CUDA_VISIBLE_DEVICES=<idle GPU> \
  python -m torchtitan.train --module ff_recipe --config capture --comm-backend fake
```

Use a GPU no other process uses: time-slicing with another process inflates
kernel times, and the gains with them.

**3. Roofline.** `python $FF/measure_hbm_bandwidth.py $OUT` on an idle GPU of the
same type.

**4. Node table.** `python $FF/node_table.py $OUT`. `outside_graph_ms` (the
optimizer) should be small, `nodes_without_bytes` 0.

**5. Candidates.** `PYTHONPATH=$FF python $SKILL/override_candidates.py $OUT`
prints the candidates by gain and writes `override_candidates.json`. Don't run
`regions.py` itself on a large eager capture: it builds and matches the lift
passes' patterns, whose search can run for hours there.

**6. One function.** `PYTHONPATH=$FF python $SKILL/override_candidates.py $OUT
--function <qualname>` (e.g. `short_convolution`, `RMSNorm.forward`) sums every call
of the function: forward, recompute replay, and the backward of that work, each
with measured time, ideal time and gap (GEMM, attention and collective kernels it
runs are reported as `hard_ms`, outside the gap). That is exactly what a `@kernel_override`
of it replaces, so it is the number to propose with, also when a candidate is a
caller of the function (see `hot_lines`). `--lines 446,447` keeps only the work
those lines of the function issue: the size of a helper before extracting it.

## How the capture works

`FusionFinderTrainer` (built by `configure_capture`) runs `engine.forward_backward`
of step 5 under a `TorchDispatchMode` that records each ATen op as a node: its
arguments as references to the nodes that produced them (a tensor first seen there,
such as a parameter, becomes a `placeholder`), its output metadata, the inputs it
writes or aliases (from the op schema), and its `match_key`; and runs it under the
profiler label `<node>: <op> (<src>)`. Multi-output ops get `getitem` nodes, as in
FX. Before the profiled step the device is drained, so that the trace holds only
that step's kernels.

Beyond the fusion finder's record format, each node has:
- `phase`: `forward`; `recompute` (a checkpoint replay, `torch.utils.checkpoint`'s
  `recompute_fn` on the stack); or `backward`.
- `stack`: the repo frames (`torchtitan/`, `torchtitan_recipes/`) that issued it,
  outermost first, each `[file, line, qualname, call]`; `call` numbers the function
  invocation (`sys.monitoring` PY_START), so two calls of one function differ.
- `fwd`: for a backward op, the forward op that created the autograd node running
  it (matched by autograd sequence number, as make_fx does).
- `issuer`: for a backward op, what issued it: `""` (autograd's backward formulas),
  `function` (an `autograd.Function.backward`), `distributed_function` (a
  `torch.distributed` one, e.g. FSDP2's post-backward) or `hook`. `node_table.py`
  files the glue of the last two as `infra`, a region boundary: that work is not
  the model's. Their ops have no `fwd`.

Compiled helpers (FlexAttention, block masks) keep running compiled: the mode sets
`ignore_compile_internals`, and the compiled call is one `inductor_compiled_code`
node.

PyTorch's `torch.utils._debug_mode.DebugMode` logs the same dispatch calls, but as
strings (or holding every argument tensor alive, `store_original_args`), without a
profiler label around each op, and its forward stack for backward ops comes from
anomaly mode, so the capture keeps its own mode.

## How regions become candidates

For each region instance, the members' forward work is located: a forward or
recompute member by its own stack, a backward member by its `fwd` op's stack. The
candidate function is the innermost invocation on all of those stacks (a recompute
stack is aligned with the forward stack where the replay enters it). Verdicts:

| verdict | meaning | change |
|---|---|---|
| `existing` | a function on the path is already `@local_compile` / `@kernel_override` | none, or swap the decorator |
| `as_is` | the function's forward runs nothing outside the candidate's regions | add `@kernel_override` |
| `extract` | the function also runs other work (GEMMs, other glue); the regions stay in one module | extract a helper around the listed `lines` |
| `cross_module` | the regions span sibling modules | only at a seam the code already has (e.g. `residual_sum_and_norm`) |

`other_forward_ops` lists what else the function runs, and `lines` the lines of the
function that lead to the regions: the span to extract.

A region that runs on across repeated blocks (one block's output glue into the
next block's norm, no GEMM between) is split by the block's child module
(`layers.3.attention`, `layers.3.ffn_norm`, `layers.4.attention_norm`), each part
taking its share of the gap by measured time: an override stays inside one
module.

Other fields:
- `swap`: `kernel_override` for a free function or staticmethod; `method` for an
  instance method, which goes with its object: a module's through a config
  override of the module (`torchtitan/config/OVERRIDE.md`).
- `overlaps`: the share of the candidate's kernel time already inside a decorated
  function it contains (a candidate that extends an existing region).
- `hot_lines`: the innermost repo frames issuing the candidate's kernel time, by
  share. When a candidate is too broad to mark (a block `forward`), the hot
  functions are the proposals; profile each with `--function`.

## From candidate to proposal

- Propose with the `--function` numbers of the function to decorate, not the
  candidate's.
- Measure the function alone at the step's shapes on an idle GPU as well. A
  capture taken next to another process inflates kernel times: bracket the gain
  between the idle gap over the capture's busy time (the rest of the step not
  inflated) and the capture's own share (inflated alike).
- Check `recipe_local_compile.json` and in-flight PRs (search the function's name
  and its module's): a function a default `local_compile` region already compiles,
  or a PR is about to replace, leaves little for a kernel override.
- Check `references/sweep_results.md`: the points already declared across the
  models, with their gains, and the functions already sized and ruled out.
- A kernel replaces everything the decorated function runs, so keep annotations
  out of it: `remat.recompute_needs_tensor`, an `spmd.local_map` boundary or
  other bookkeeping inside the function would be skipped. Put the override on the
  local math below them, extracting a helper if needed.
- The ideal time of a recompute or backward phase counts what eager saves for
  backward (the forward work's outputs that backward reads) as traffic. A kernel
  that recomputes them moves less, so for functions with large saved
  intermediates the gap is a lower bound.

## Traps

- **Contention.** Check `nvidia-smi` before a capture; rerun one taken next to a busy
  process.
- **Fake process group.** Collectives do no communication, and Dist-MoE's fused ops
  run with every EP peer sending this rank's tokens; set
  `dist_moe_runtime.scratch_capacity_factor` to the EP degree.
- **Host overhead.** The capture's Python overhead leaves the GPU mostly idle;
  rank by kernel time (as the scripts do), not step time.
- **One microbatch, one stage.** Gradient accumulation repeats the same instances;
  with pipeline parallelism a capture sees one stage's layers and, only on the last
  stage, the loss. The smallest microbatch count the schedule accepts (the PP
  degree for interleaved schedules) keeps the per-microbatch shapes.
- **Fake pipeline receives.** Under the fake process group a receive leaves its
  buffer as it was allocated, so a later stage computes on whatever memory held.
  If that makes the loss non-finite before step 5, fill the receive buffers in the
  recipe (outside the captured step).
- **Production compiles some regions.** `recipe_local_compile.json` lists the
  `local_compile` regions the recipe enables: their gain over production is what
  Inductor leaves, not the eager gap.
