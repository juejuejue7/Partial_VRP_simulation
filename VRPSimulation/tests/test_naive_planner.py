"""实验3 朴素规划器(nearest / random)与粘滞记忆的受入。spec §2、§8.2。"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from vrpsim.contracts.mission import MissionConfig
from vrpsim.contracts.planner_memo import (ALL_SOLVERS, NAIVE_SOLVERS, OWNER_NONE,
                                           PlannerMemo)
from vrpsim.naive_planner import plan_naive, stable_owner


def test_memo_empty_and_mark_seen_only_first_time():
    m = PlannerMemo.empty(3)
    assert np.isnan(m.first_seen_t_s).all()
    assert (m.owner == OWNER_NONE).all() and m.owner.dtype == np.int32
    m.mark_seen(1, 10.0)
    m.mark_seen(1, 20.0)                     # 第二次不覆盖
    assert m.first_seen_t_s[1] == 10.0


def test_solver_values_and_seed_default():
    assert ALL_SOLVERS == ("exact", "ortools", "greedy", "nearest", "random")
    assert NAIVE_SOLVERS == ("nearest", "random")
    assert MissionConfig().planner_seed == 0
    for s in ALL_SOLVERS:
        assert MissionConfig(solver=s).solver == s
    with pytest.raises(ValueError):
        MissionConfig(solver="auction")


_STARTS = [np.array([0.0, 0.0]), np.array([0.0, 100.0])]


def _memo(first_seen):
    m = PlannerMemo.empty(len(first_seen))
    m.first_seen_t_s[:] = first_seen
    return m


def test_nearest_assigns_by_distance_and_is_sticky():
    tg = np.array([[10.0, 10.0], [10.0, 90.0]])
    wp = np.array([1, 2])
    m = _memo([1.0, 2.0])
    r = plan_naive("nearest", _STARTS, np.array([0, 1]), tg, wp, m, 0)
    assert r == [[0], [1]]
    assert list(m.owner) == [0, 1]
    # 两台都挪到对面:无记忆的话会换人;粘滞 ⇒ 不变
    r2 = plan_naive("nearest", _STARTS[::-1], np.array([0, 1]), tg, wp, m, 0)
    assert list(m.owner) == [0, 1] and r2 == [[0], [1]]


def test_nearest_equidistant_picks_lower_id():
    m = _memo([1.0])
    plan_naive("nearest", _STARTS, np.array([0]), np.array([[5.0, 50.0]]),
               np.array([7]), m, 0)
    assert m.owner[0] == 0


def test_fifo_tie_broken_by_waypoint_id():
    """pool 下标顺序 ≠ waypoint_id 顺序(合成场景就是这样);同拍揭示时按 id。"""
    tg = np.array([[10.0, 10.0], [11.0, 10.0], [12.0, 10.0]])
    wp = np.array([30, 5, 17])
    m = _memo([4.0, 4.0, 3.0])
    r = plan_naive("nearest", _STARTS, np.array([0, 1, 2]), tg, wp, m, 0)
    assert r[0] == [2, 1, 0]          # t=3 的先;t=4 两个按 id 5 < 30


def test_fifo_nan_first_seen_goes_last():
    tg = np.array([[10.0, 10.0], [11.0, 10.0]])
    m = _memo([np.nan, 8.0])
    r = plan_naive("nearest", _STARTS, np.array([0, 1]), tg, np.array([1, 2]), m, 0)
    assert r[0] == [1, 0]


def test_routes_index_pool_positions_not_target_indices():
    tg = np.array([[10.0, 10.0]] * 5)
    m = _memo([0.0] * 5)
    r = plan_naive("nearest", _STARTS, np.array([3, 4]), tg, np.arange(1, 6), m, 0)
    assert sorted(r[0] + r[1]) == [0, 1]              # pool 内位置
    assert m.owner[3] == 0 and m.owner[4] == 0 and m.owner[0] == OWNER_NONE


def test_random_owner_depends_only_on_seed_and_waypoint_id():
    ids = np.arange(1, 45)
    a = [stable_owner(3, int(w), 2) for w in ids]
    assert a == [stable_owner(3, int(w), 2) for w in ids]
    assert set(a) == {0, 1}
    per_seed = [tuple(stable_owner(s, int(w), 2) for w in ids) for s in range(5)]
    assert len(set(per_seed)) == 5                     # 5 个种子归属不全相同
    m = _memo([0.0] * 44)
    plan_naive("random", _STARTS, np.arange(44), np.zeros((44, 2)), ids, m, 3)
    assert list(m.owner) == a


def test_random_owner_independent_of_pythonhashseed():
    code = ("from vrpsim.naive_planner import stable_owner;"
            "print([stable_owner(2, w, 2) for w in range(1, 30)])")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    outs = []
    for hs in ("0", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hs,
                   PYTHONPATH=os.pathsep.join([root, os.path.dirname(root)]))
        outs.append(subprocess.run([sys.executable, "-c", code], env=env, cwd=root,
                                   capture_output=True, text=True, check=True).stdout)
    assert outs[0] == outs[1]


def test_plan_naive_rejects_non_naive_solver():
    with pytest.raises(ValueError):
        plan_naive("exact", _STARTS, np.array([0]), np.zeros((1, 2)), np.array([1]),
                   _memo([0.0]), 0)
