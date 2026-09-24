"""[实验3 / D28] 朴素规划器:粘滞分配 + FIFO。

与 `planner.solve_minmax_vrp_from` 同一返回形状(routes[i] = pool 内位置序列),
故 `plan_round` 的截断/投影/Assignment 组装一行不用改。

语义(D28):
  owner 一经写入永不改 —— 实时调整是局部VRP 的特征,朴素规划器不享有;
  每台序列按 first_seen_t_s 升序(NaN 视为 +∞,排最后),平局按 waypoint_id 升序。
"""
from __future__ import annotations

import hashlib
import math
from typing import List, Sequence

import numpy as np

from .contracts.planner_memo import NAIVE_SOLVERS, OWNER_NONE, PlannerMemo

__all__ = ["stable_owner", "plan_naive"]


def stable_owner(seed: int, waypoint_id: int, n_vehicles: int) -> int:
    """random 的归属:只由 (seed, waypoint_id) 决定。

    ⚠ 不用内建 hash —— 它受 PYTHONHASHSEED 影响,跨进程不可复现。
    """
    h = hashlib.blake2b(f"{int(seed)}:{int(waypoint_id)}".encode("ascii"), digest_size=8)
    return int.from_bytes(h.digest(), "little") % int(n_vehicles)


def _assign_owners(solver: str, starts: Sequence[np.ndarray], pool: np.ndarray,
                   targets_ned: np.ndarray, waypoint_ids: np.ndarray,
                   memo: PlannerMemo, seed: int) -> None:
    n = len(starts)
    for j in pool:
        j = int(j)
        if memo.owner[j] != OWNER_NONE:
            continue                                  # 粘滞:已归属者不重判
        if solver == "nearest":
            p = np.asarray(targets_ned[j], dtype=float).reshape(2)
            d = [float(np.hypot(*(p - np.asarray(s, dtype=float).reshape(2))))
                 for s in starts]
            memo.owner[j] = int(np.argmin(d))         # argmin 取首个最小 ⇒ 等距取 id 小
        else:
            memo.owner[j] = stable_owner(seed, int(waypoint_ids[j]), n)


def plan_naive(solver: str, starts_ned: Sequence[np.ndarray], pool: np.ndarray,
               targets_ned: np.ndarray, waypoint_ids: np.ndarray,
               memo: PlannerMemo, seed: int) -> List[List[int]]:
    if solver not in NAIVE_SOLVERS:
        raise ValueError(f"plan_naive 只接受 {NAIVE_SOLVERS}: {solver!r}")
    pool = np.asarray(pool, dtype=int).reshape(-1)
    _assign_owners(solver, starts_ned, pool, targets_ned, waypoint_ids, memo, seed)

    def key(k: int):
        fs = float(memo.first_seen_t_s[int(pool[k])])
        return (math.inf if math.isnan(fs) else fs, int(waypoint_ids[int(pool[k])]))

    routes: List[List[int]] = [[] for _ in starts_ned]
    for k in sorted(range(pool.size), key=key):
        routes[int(memo.owner[int(pool[k])])].append(k)
    return routes
