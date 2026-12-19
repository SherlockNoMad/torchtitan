# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Map the fusion regions of an eager capture to ``@kernel_override`` candidates.

    python override_candidates.py <capture dir> [--min-gap-ms 0.05]
    python override_candidates.py <capture dir> --function <qualname> [--lines 12,13]

Reads what ``eager_capture.py``, ``node_table.py`` and ``hbm_bandwidth.json`` wrote,
forms regions with the GraphTrainer fusion finder's ``regions.find_regions``, and
writes ``override_candidates.json``, ranked by estimated end-to-end gain.

A ``@kernel_override`` replaces one Python function, forward and backward. So each
region instance is mapped to the innermost repo function invocation that issued
all of its forward work: forward members themselves, recompute members (a replay
of forward code), and for backward members the forward op whose autograd node ran
them. Instances that map to the same function form one candidate.

Verdicts, per candidate:

- ``existing``: the instances lie inside an ``@local_compile`` or
  ``@kernel_override`` function (already marked).
- ``as_is``: the function's forward launches no kernel outside the candidate's
  regions, and nothing that a glue kernel cannot absorb: decorate it as it is.
- ``extract``: the function also runs other work (GEMMs, other glue); the regions
  sit within one module, so a small helper can be extracted around their lines.
- ``cross_module``: the regions span sibling modules; marking them would move code
  across a module boundary.

Gain: a kernel at the HBM roofline saves ``gap`` = measured kernel time minus ideal
time (bytes read from outside plus bytes written for outside, over the measured
bandwidth), summed over instances. ``gain_pct`` is the gap over GPU busy time,
which approximates the step time when the step is replayed as an accelerator
graph; ``gain_pct_at_80`` assumes the kernel reaches 80% of the roofline.

``--function`` profiles one function instead: every call's forward work, its
recompute replay and the backward of that work, per phase, with the gap a kernel
override of it would close.
"""

import argparse
import ast
import csv
import gzip
import json
import os
import re
from collections import Counter, defaultdict

from regions import find_regions

_REALISTIC_EFFICIENCY = 0.8
_DECORATORS = ("local_compile", "kernel_override")
# Work a glue kernel cannot absorb.
_HARD = ("gemm", "attention", "fused_moe", "collective")


def _repo_root() -> str:
    # The checkout this script is in (``.claude/skills/eager_fusion_finder/scripts``),
    # where the capture ran: an installed ``torchtitan`` may be another checkout.
    return os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 4))


class _Source:
    """Function definitions of repo files, by (file, qualname)."""

    def __init__(self, root: str) -> None:
        self.root = root
        self._defs: dict[str, dict[str, dict]] = {}

    def defs(self, path: str) -> dict[str, dict]:
        if path not in self._defs:
            self._defs[path] = self._parse(path)
        return self._defs[path]

    def _parse(self, path: str) -> dict[str, dict]:
        try:
            with open(os.path.join(self.root, path)) as f:
                tree = ast.parse(f.read())
        except (OSError, SyntaxError):
            return {}
        out: dict[str, dict] = {}

        def visit(node: ast.AST, prefix: str) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    visit(child, f"{prefix}{child.name}.")
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qualname = f"{prefix}{child.name}"
                    marks = []
                    for dec in child.decorator_list:
                        call = dec.func if isinstance(dec, ast.Call) else dec
                        name = getattr(call, "id", None) or getattr(call, "attr", None)
                        if (
                            name in _DECORATORS
                            and isinstance(dec, ast.Call)
                            and dec.args
                        ):
                            arg = dec.args[0]
                            label = arg.value if isinstance(arg, ast.Constant) else "?"
                            marks.append(f"{name}:{label}")
                    decorators = {
                        getattr(d, "id", None) or getattr(d, "attr", None)
                        for d in child.decorator_list
                    }
                    params = [a.arg for a in child.args.args]
                    # A kernel override replaces a free function or staticmethod;
                    # an instance method goes with its object (a module's, through
                    # a config override of the module).
                    is_method = (
                        isinstance(node, ast.ClassDef)
                        and "staticmethod" not in decorators
                        and params[:1] == ["self"]
                    )
                    out[qualname] = {
                        "line": child.lineno,
                        "marks": marks,
                        "swap": "method" if is_method else "kernel_override",
                    }
                    visit(child, f"{qualname}.<locals>.")

        visit(tree, "")
        return out

    def info(self, path: str, qualname: str) -> dict:
        return self.defs(path).get(
            qualname, {"line": 0, "marks": [], "swap": "kernel_override"}
        )


def _frame(entry: list) -> tuple[str, str, int]:
    """(file, qualname, invocation) of a stack entry."""
    return entry[0], entry[2], entry[3]


def _common_depth(stacks: list[list]) -> int:
    """Length of the common prefix of ``stacks``, by function invocation."""
    depth = min(len(s) for s in stacks)
    for i in range(depth):
        if len({_frame(s[i]) for s in stacks}) > 1:
            return i
    return depth


def _merge_replay(orig: list, replay: list) -> tuple[list, int]:
    """The common function path of a forward path and a recompute path, and the
    shift from an index in ``orig`` to the same frame in ``replay``.

    A recompute replays forward code from backward, so its outer frames differ; the
    paths are aligned where the replay enters the forward path (same function, and
    the same call lines down from there)."""
    best = (0, 0, 0)  # (matched frames, orig index, replay index)
    for j, entry in enumerate(replay):
        for i, other in enumerate(orig):
            if (other[0], other[2]) != (entry[0], entry[2]):
                continue
            k = 1
            while (
                i + k < len(orig)
                and j + k < len(replay)
                and orig[i + k - 1][1] == replay[j + k - 1][1]
                and (orig[i + k][0], orig[i + k][2])
                == (replay[j + k][0], replay[j + k][2])
            ):
                k += 1
            if (k, i) > best[:2]:
                best = (k, i, j)
    k, i, j = best
    if k == 0:
        return orig, 0
    return orig[: i + k], j - i


def _block_key(fqn: str) -> str:
    """The block-level module of a member: ``<blocks>.<i>.<child>`` inside a
    repeated block (``layers.3.attention``, ``layers.3.ffn_norm``), else the
    top-level module."""
    parts = fqn.split(".") if fqn else []
    if len(parts) >= 2 and parts[1].isdigit():
        return ".".join(parts[:3])
    return parts[0] if parts else ""


def _module_lca(fqns: list[str]) -> str:
    parts = [f.split(".") if f else [] for f in fqns]
    out = []
    for level in zip(*parts, strict=False):
        if len(set(level)) > 1:
            break
        out.append(level[0])
    return ".".join(out)


def _function_profile(
    nodes: dict,
    table: dict,
    hbm_gbps: float,
    busy_ms: float,
    qualname: str,
    lines: set[int] | None,
) -> dict:
    """Measured and ideal time of every call of the function ``qualname``: its
    forward work (first run and recompute replay) and the backward of that work,
    which is what a kernel override of it replaces. With ``lines``, only the work
    those lines of the function issue: a helper extracted around them.
    ``qualname`` may be prefixed with its file, ``<file>:<qualname>``.

    GEMM, attention, collective and fused-MoE kernels the function runs are
    reported as ``hard_ms`` and left out of the gap: a glue kernel would not
    absorb them.

    Ideal time per call and phase: the bytes it reads from outside (through views
    only: the views' bytes) plus the bytes it writes that are used outside, over
    the HBM bandwidth, as for regions."""
    from node_table import input_nodes

    def kernel_us(n: str) -> float:
        return float(table[n]["kernel_us"]) if n in table else 0.0

    def hard(n: str) -> bool:
        return n in table and table[n]["category"] in _HARD

    path, _, qualname = qualname.rpartition(":")

    def out_bytes(n: str) -> int:
        return int(table[n]["out_bytes"] or 0) if n in table else 0

    inputs = {
        name: list(dict.fromkeys(input_nodes([n["args"], n["kwargs"]])))
        for name, n in nodes.items()
    }
    users: dict[str, list[str]] = defaultdict(list)
    for name in nodes:
        for a in inputs[name]:
            users[a].append(name)
    calls: dict[tuple[str, int], list[str]] = defaultdict(list)
    for name, n in nodes.items():
        if n["op"] != "call_function":
            continue
        origin = nodes.get(n.get("fwd") or "") if n["phase"] == "backward" else n
        frame = next(
            (
                e
                for e in (origin or {}).get("stack") or []
                if e[2] == qualname
                and (not path or e[0] == path)
                and (lines is None or e[1] in lines)
            ),
            None,
        )
        if frame is not None:
            calls[(n["phase"], frame[3])].append(name)

    def measure(members: list[str]) -> tuple[float, float]:
        mset = set(members)
        nbytes = 0
        for a in dict.fromkeys(x for m in members for x in inputs[m] if x not in mset):
            readers = [m for m in users[a] if m in mset]
            if all(kernel_us(m) == 0 for m in readers):
                nbytes += min(out_bytes(a), sum(out_bytes(m) for m in readers))
            else:
                nbytes += out_bytes(a)
        written = set()
        for m in members:
            if all(u in mset for u in users[m]):
                continue
            while kernel_us(m) == 0 and inputs[m] and inputs[m][0] in mset:
                m = inputs[m][0]
            if kernel_us(m) > 0 and m not in written:
                written.add(m)
                nbytes += out_bytes(m)
        return (
            sum(kernel_us(m) for m in members) / 1e3,
            sum(kernel_us(m) for m in members if hard(m)) / 1e3,
            nbytes / (hbm_gbps * 1e6),
        )

    phases: dict[str, dict] = {}
    ops: Counter = Counter()
    for (phase, _), members in calls.items():
        measured_ms, hard_ms, ideal_ms = measure(members)
        p = phases.setdefault(
            phase,
            {
                "calls": 0,
                "measured_ms": 0.0,
                "hard_ms": 0.0,
                "ideal_ms": 0.0,
                "gap_ms": 0.0,
            },
        )
        p["calls"] += 1
        p["measured_ms"] += measured_ms
        p["hard_ms"] += hard_ms
        p["ideal_ms"] += ideal_ms
        p["gap_ms"] += max(measured_ms - hard_ms - ideal_ms, 0.0)
        for m in members:
            if kernel_us(m) > 0:
                ops[(phase, nodes[m]["target"])] += kernel_us(m) / 1e3
    gap_ms = sum(p["gap_ms"] for p in phases.values())
    return {
        "function": f"{path}:{qualname}" if path else qualname,
        "phases": {
            k: {x: round(y, 3) for x, y in v.items()} for k, v in phases.items()
        },
        "gap_ms": round(gap_ms, 3),
        "gain_pct": round(100 * gap_ms / busy_ms, 3),
        "top_ops_ms": {f"{ph} {t}": round(v, 3) for (ph, t), v in ops.most_common(10)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("capture_dir")
    parser.add_argument("--min-gap-ms", type=float, default=0.05)
    parser.add_argument(
        "--function",
        help="profile every call of this function (qualname) instead: what a "
        "kernel override of it would replace, and its gap",
    )
    parser.add_argument(
        "--lines",
        help="with --function: only the work these lines of the function issue "
        "(comma-separated line numbers), to size a helper before extracting it",
    )
    args = parser.parse_args()
    root = args.capture_dir
    repo = _repo_root()
    source = _Source(repo)
    if args.function:
        with gzip.open(os.path.join(root, "graph.jsonl.gz"), "rt") as f:
            nodes = {r["name"]: r for r in map(json.loads, f)}
        with open(os.path.join(root, "node_table.csv")) as f:
            table = {r["name"]: r for r in csv.DictReader(f)}
        with open(os.path.join(root, "step_budget.json")) as f:
            busy_ms = json.load(f)["gpu_busy_ms"]
        with open(os.path.join(root, "hbm_bandwidth.json")) as f:
            hbm_gbps = json.load(f)["hbm_gbps"]
        lines = {int(x) for x in args.lines.split(",")} if args.lines else None
        profile = _function_profile(
            nodes, table, hbm_gbps, busy_ms, args.function, lines
        )
        print(json.dumps({"gpu_busy_ms": busy_ms, **profile}, indent=1))
        return

    with gzip.open(os.path.join(root, "graph.jsonl.gz"), "rt") as f:
        nodes = {r["name"]: r for r in map(json.loads, f)}
    with open(os.path.join(root, "node_table.csv")) as f:
        table = {r["name"]: r for r in csv.DictReader(f)}
    with open(os.path.join(root, "step_budget.json")) as f:
        budget = json.load(f)
    recipe_regions: list[str] = []
    if os.path.exists(os.path.join(root, "recipe_local_compile.json")):
        with open(os.path.join(root, "recipe_local_compile.json")) as f:
            recipe_regions = json.load(f)["regions"]
    busy_ms = budget["gpu_busy_ms"]
    floor_ms, regions = find_regions(root, patterns=False)

    def kernel_us(name: str) -> float:
        return float(table[name]["kernel_us"]) if name in table else 0.0

    def category(name: str) -> str:
        return table[name]["category"] if name in table else "input"

    # Forward work (first run or recompute replay) of each function invocation:
    # (file, qualname, call) -> nodes.
    invocation_nodes: dict[tuple, list[str]] = defaultdict(list)
    for name, n in nodes.items():
        if n["phase"] in ("forward", "recompute") and n.get("stack"):
            for entry in n["stack"]:
                invocation_nodes[_frame(entry)].append(name)

    def forward_equivalent(name: str) -> tuple[str, str] | None:
        """(group, node): the node whose stack locates the member's forward work;
        group "orig" for forward code as first run, "recompute" for its replay."""
        n = nodes[name]
        if n["phase"] == "forward":
            return ("orig", name) if n.get("stack") else None
        if n["phase"] == "recompute":
            return ("recompute", name) if n.get("stack") else None
        fwd = n.get("fwd")
        if fwd and nodes[fwd].get("stack"):
            return ("orig", fwd)
        return None

    candidates: dict[tuple, dict] = {}
    unmapped_ms = 0.0

    def add_part(
        region_id: str,
        located: list,
        gap_us: float,
        measured_us: float,
        ideal_us: float,
    ) -> None:
        nonlocal unmapped_ms
        working = [m for m, _ in located]
        mapped = [e for _, e in located]
        groups: dict[str, list[str]] = defaultdict(list)
        for group, node in mapped:
            groups[group].append(node)
        # Per group the common invocation; across groups (first run vs replay)
        # the common function path.
        paths = {}
        for group, group_nodes in groups.items():
            stacks = [nodes[x]["stack"] for x in group_nodes]
            paths[group] = stacks[0][: _common_depth(stacks)]
        shift = {"orig": 0, "recompute": 0}
        if len(paths) == 2:
            path, shift["recompute"] = _merge_replay(paths["orig"], paths["recompute"])
        else:
            path = next(iter(paths.values()))
        if not path:
            unmapped_ms += gap_us / 1e3
            return
        fn_file, _, fn_qualname, _ = path[-1]
        fn = source.info(fn_file, fn_qualname)
        # Already marked: a decorated function on every member's path.
        marks = [
            mark for entry in path for mark in source.info(entry[0], entry[2])["marks"]
        ]
        fwd_nodes = [node for _, node in mapped]
        depth = len(path)
        # Members whose work runs inside a decorated function below the
        # candidate: the candidate overlaps an existing region.
        inner_us: dict[str, float] = defaultdict(float)
        for member, (group, x) in zip(working, mapped, strict=True):
            stack = nodes[x]["stack"]
            inner = {
                mark
                for entry in stack[depth + shift[group] :]
                for mark in source.info(entry[0], entry[2])["marks"]
            }
            for mark in inner:
                inner_us[mark] += kernel_us(member)
        # The line of the function each member's work goes through.
        lines = sorted(
            {
                nodes[x]["stack"][depth - 1 + shift[group]][1]
                for group, x in mapped
                if len(nodes[x]["stack"]) >= depth + shift[group]
            }
        )
        modules = [nodes[m]["module_fqn"] for m in working]
        # The invocation (first run if any) whose other forward work decides
        # whether the function can be marked as it is.
        group = "orig" if "orig" in groups else "recompute"
        invocation = _frame(nodes[groups[group][0]]["stack"][depth - 1 + shift[group]])
        key = (fn_file, fn_qualname)
        c = candidates.setdefault(
            key,
            {
                "function": f"{fn_file}:{fn['line']} {fn_qualname}",
                "file": fn_file,
                "qualname": fn_qualname,
                "def_line": fn["line"],
                "swap": fn["swap"],
                "marks": sorted(set(marks)),
                "inner_marks_us": defaultdict(float),
                "working_us": 0.0,
                "leaf_us": Counter(),
                "regions": Counter(),
                "instances": 0,
                "measured_ms": 0.0,
                "ideal_ms": 0.0,
                "gap_ms": 0.0,
                "phases": set(),
                "modules": set(),
                "module_lcas": set(),
                "lines": set(),
                "ops": Counter(),
                "invocations": defaultdict(set),
            },
        )
        c["regions"][region_id] += 1
        for mark, us in inner_us.items():
            c["inner_marks_us"][mark] += us
        c["working_us"] += sum(kernel_us(m) for m in working)
        for member, (_, x) in zip(working, mapped, strict=True):
            leaf = nodes[x]["stack"][-1]
            c["leaf_us"][f"{leaf[0]}:{leaf[1]} {leaf[2]}"] += kernel_us(member)
        c["instances"] += 1
        c["measured_ms"] += measured_us / 1e3
        c["ideal_ms"] += ideal_us / 1e3
        c["gap_ms"] += gap_us / 1e3
        c["phases"] |= {nodes[m]["phase"] for m in working}
        c["modules"] |= {re.sub(r"\blayers\.\d+", "layers.*", m) for m in modules}
        c["module_lcas"].add(re.sub(r"\blayers\.\d+", "layers.*", _module_lca(modules)))
        c["lines"] |= set(lines)
        c["ops"].update(
            nodes[m]["target"].removeprefix("aten.").removesuffix(".default")
            for m in working
        )
        c["invocations"][invocation] |= set(fwd_nodes)

    for region in regions:
        for members, stats in zip(
            region["members"], region["instance_stats"], strict=True
        ):
            gap_us = max(stats["measured_us"] - stats["ideal_us"], 0.0)
            working = [m for m in members if kernel_us(m) > 0]
            # Members whose forward work is unknown (autograd nodes no forward op
            # created) don't locate the function; their share of the gap, by
            # measured time, stays unmapped.
            located = [(m, forward_equivalent(m)) for m in working]
            unlocated_us = sum(kernel_us(m) for m, e in located if e is None)
            located = [(m, e) for m, e in located if e is not None]
            if not located:
                unmapped_ms += gap_us / 1e3
                continue
            share = 1 - unlocated_us / max(stats["measured_us"], 1e-9)
            unmapped_ms += gap_us * (1 - share) / 1e3
            gap_us *= share
            # A region that runs on across blocks (no GEMM between one block's
            # output glue and the next block's norm) is split at the block
            # boundaries: a kernel override stays inside one module. Each part
            # takes its share of the gap by measured time.
            parts: dict[str, list] = defaultdict(list)
            for m, e in located:
                parts[_block_key(nodes[m]["module_fqn"])].append((m, e))
            located_us = sum(kernel_us(m) for m, _ in located)
            for part in parts.values():
                part_share = sum(kernel_us(m) for m, _ in part) / max(located_us, 1e-9)
                add_part(
                    region["id"],
                    part,
                    gap_us * part_share,
                    share * part_share * stats["measured_us"],
                    share * part_share * stats["ideal_us"],
                )

    out = []
    for c in candidates.values():
        # Forward work of the function's invocations outside the candidate's
        # instances, by category, and the ops behind it.
        c["other_work"], other_ops = Counter(), Counter()
        for invocation, own in c["invocations"].items():
            for x in invocation_nodes.get(invocation, []):
                if kernel_us(x) > 0 and x not in own:
                    c["other_work"][category(x)] += 1
                    other_ops[nodes[x]["target"].removeprefix("aten.")] += 1
        c["other_work"] = {
            k: v / len(c["invocations"]) for k, v in c["other_work"].items()
        }
        hard = {k: v for k, v in c["other_work"].items() if k in _HARD}
        if c["marks"]:
            verdict = "existing"
        elif not c["other_work"]:
            verdict = "as_is"
        elif (
            len(c["module_lcas"]) == 1
            and all(m.startswith(next(iter(c["module_lcas"]))) for m in c["modules"])
            and not any(
                # Members in sibling modules under the common one.
                len(
                    {
                        m[len(lca) :].lstrip(".").split(".")[0]
                        for m in c["modules"]
                        if m != lca
                    }
                )
                > 1
                for lca in c["module_lcas"]
            )
        ):
            verdict = "extract"
        else:
            verdict = "cross_module"
        realistic_ms = max(
            c["measured_ms"] - c["ideal_ms"] / _REALISTIC_EFFICIENCY, 0.0
        )
        out.append(
            {
                "function": c["function"],
                "file": c["file"],
                "qualname": c["qualname"],
                "def_line": c["def_line"],
                # "kernel_override" for a free function or staticmethod; "method"
                # for an instance method, which goes with its object (a module's
                # through a config override, OVERRIDE.md).
                "swap": c["swap"],
                "verdict": verdict,
                "marks": c["marks"],
                # Share of the candidate's kernel time already inside a
                # decorated function it contains (an existing region it extends).
                "overlaps": {
                    mark: round(us / max(c["working_us"], 1e-9), 3)
                    for mark, us in sorted(c["inner_marks_us"].items())
                },
                "gap_ms": round(c["gap_ms"], 3),
                "gain_pct": round(100 * c["gap_ms"] / busy_ms, 3),
                "gain_pct_at_80": round(100 * realistic_ms / busy_ms, 3),
                "measured_ms": round(c["measured_ms"], 3),
                "ideal_ms": round(c["ideal_ms"], 3),
                "instances": c["instances"],
                "regions": dict(c["regions"]),
                "phases": sorted(c["phases"]),
                "modules": sorted(c["modules"]),
                # The innermost module holding every instance's members.
                "module_lca": sorted(c["module_lcas"]),
                "lines": sorted(c["lines"]),
                "other_forward_work_per_call": c["other_work"],
                "other_forward_ops": dict(other_ops.most_common(8)),
                "other_hard_work": hard,
                # Where the candidate's kernel time is issued (innermost repo
                # frame of its forward work), by share: the functions to look at
                # when the candidate itself is too broad to mark.
                "hot_lines": {
                    k: round(v / max(c["working_us"], 1e-9), 3)
                    for k, v in c["leaf_us"].most_common(8)
                },
                "ops": dict(c["ops"].most_common()),
            }
        )
    out.sort(key=lambda c: -c["gap_ms"])
    result = {
        "capture_dir": os.path.abspath(root),
        "gpu_busy_ms": busy_ms,
        "profit_floor_ms": round(floor_ms, 3),
        "recipe_local_compile_regions": recipe_regions,
        "total_region_gap_ms": round(sum(r["gap_ms"] for r in regions), 3),
        "unmapped_gap_ms": round(unmapped_ms, 3),
        "candidates": out,
    }
    with open(os.path.join(root, "override_candidates.json"), "w") as f:
        json.dump(result, f, indent=1)

    print(
        f"GPU busy {busy_ms:.1f} ms; region gap {result['total_region_gap_ms']:.1f} ms "
        f"({100 * result['total_region_gap_ms'] / busy_ms:.1f}%), unmapped "
        f"{unmapped_ms:.1f} ms; recipe local_compile: {recipe_regions}"
    )
    print(
        f"{'gap_ms':>7s} {'gain%':>6s} {'@80%':>6s} {'inst':>5s}  verdict       function  [ops]"
    )
    for c in out:
        if c["gap_ms"] < args.min_gap_ms:
            continue
        ops = ", ".join(f"{k} x{v}" for k, v in list(c["ops"].items())[:5])
        mark = f" {c['marks']}" if c["marks"] else ""
        if c["swap"] == "method":
            mark += " [method]"
        if c["overlaps"]:
            mark += f" overlaps {c['overlaps']}"
        if c["verdict"] == "cross_module":
            mark += f" (within {', '.join(c['module_lca']) or '<root>'})"
        print(
            f"{c['gap_ms']:7.2f} {c['gain_pct']:6.2f} {c['gain_pct_at_80']:6.2f} "
            f"{c['instances']:5d}  {c['verdict']:12s}  {c['function']}{mark}  [{ops}]"
        )


if __name__ == "__main__":
    main()
