"""[实验3] 规划器消融的公共件:实例表、逐位指纹、分析口径纯函数。

spec:docs/superpowers/specs/2026-09-25-planner-ablation-design.md
脚本 21a / 21 / 22 只做 I/O,口径全部在这里,便于单测。
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Tuple

import numpy as np

# (spec_id, seed, leaf);leaf 与 data/arms/、logs/arms/ 的目录名一致。
INSTANCES: Tuple[Tuple[str, int, str], ...] = (
    ("S0", 0, "S0_seed0"), ("S5a", 0, "S5a_seed0"), ("S5b", 0, "S5b_seed0"),
) + tuple((s, k, f"{s}_seed{k}") for s in ("S1", "S2", "S3") for k in range(5))

_HERE = os.path.dirname(os.path.abspath(__file__))
FINGERPRINT_FIXTURE = os.path.join(os.path.dirname(_HERE), "tests", "fixtures",
                                   "exp3_exact_fingerprints.json")

_PLAN_STATS_WALL_COL = 7      # plan_stats 列序见 mission.MissionResult.plan_stats


def load_instance_world(spec_id: str, seed: int):
    """读实验2 落盘的合成场景(同 17_compare_arms.py --synth)。"""
    from .synth import synth_scenario_dir
    from .world import load_world
    return load_world(os.path.join(synth_scenario_dir(spec_id, seed), "world.npz"))


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _drop_wall(obj):
    """递归删去键名含 'wall' 的项 —— 挂钟量,宿主机相关,不属于仿真结果。"""
    if isinstance(obj, dict):
        return {k: _drop_wall(v) for k, v in obj.items() if "wall" not in k}
    if isinstance(obj, list):
        return [_drop_wall(v) for v in obj]
    return obj


def mission_fingerprint(npz_path: str) -> Dict[str, str]:
    """`save_result` 产物的逐位指纹:npz 每个键一条 + assignments.json 一条 + timeline.csv 一条。

    唯一排除的是挂钟量(plan_stats 第 7 列、json 里键名含 'wall' 的项)。
    """
    out: Dict[str, str] = {}
    with np.load(npz_path, allow_pickle=False) as d:
        for k in sorted(d.files):
            a = np.ascontiguousarray(d[k])
            if k == "plan_stats" and a.ndim == 2 and a.shape[1] > _PLAN_STATS_WALL_COL:
                a = a.copy()
                a[:, _PLAN_STATS_WALL_COL] = 0.0
            out[k] = _sha(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    base = os.path.splitext(npz_path)[0]
    js = base + "_assignments.json"
    if os.path.exists(js):
        with open(js, encoding="utf-8") as f:
            obj = _drop_wall(json.load(f))
        out["assignments_json"] = _sha(json.dumps(obj, sort_keys=True,
                                                  ensure_ascii=False).encode("utf-8"))
    csv_p = base + "_timeline.csv"
    if os.path.exists(csv_p):
        with open(csv_p, "rb") as f:
            out["timeline_csv"] = _sha(f.read())
    return out


def compare_fingerprints(base: Dict[str, str], new: Dict[str, str]) -> List[str]:
    """不一致的键(只看 base 里有的键;new 多出的键 —— 如 first_seen_t_s —— 不算差异)。"""
    return sorted(k for k in base if new.get(k) != base[k])


ARCHS = ("vrp", "twophase")
PLANNERS = ("exact", "greedy", "nearest", "random")
RANDOM_SEEDS = (0, 1, 2, 3, 4)


def run_grid(planners=PLANNERS, seeds=RANDOM_SEEDS) -> List[Tuple[str, str, int]]:
    """(arch, planner, planner_seed)。只有 random 展开种子;其余种子恒 0(规划器不读它)。"""
    out: List[Tuple[str, str, int]] = []
    for arch in ARCHS:
        for p in planners:
            for s in (seeds if p == "random" else (0,)):
                out.append((arch, p, int(s)))
    return out


def run_id(arch: str, planner: str, seed: int) -> str:
    return f"{arch}_{planner}" + (f"_s{seed}" if planner == "random" else "")
