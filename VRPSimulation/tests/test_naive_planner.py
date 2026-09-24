"""实验3 朴素规划器(nearest / random)与粘滞记忆的受入。spec §2、§8.2。"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from msim.geometry.window import window_contains_world

from vrpsim.contracts.config import mothra_window_config
from vrpsim.contracts.mission import MissionConfig
from vrpsim.contracts.planner_memo import (ALL_SOLVERS, NAIVE_SOLVERS, OWNER_NONE,
                                           PlannerMemo)
from vrpsim.contracts.twophase import TwoPhaseConfig
from vrpsim.mission import run_mission
from vrpsim.naive_planner import plan_naive, stable_owner
from vrpsim.planner import plan_round
from vrpsim.twophase import run_twophase
from vrpsim.world import build_mothra_world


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


@pytest.fixture(scope="module")
def mw():
    return build_mothra_world()


@pytest.fixture(scope="module")
def naive_runs(mw):
    return {s: run_mission(MissionConfig(solver=s, max_mission_time_s=40000.0), mw)
            for s in ("nearest", "random")}


def test_plan_round_naive_requires_memo(mw):
    cfg = MissionConfig(solver="nearest")
    with pytest.raises(ValueError):
        plan_round(t_plan_s=0.0, t_deliver_s=0.0, follower_positions=_STARTS,
                   targets_ned=mw.dataset.targets_ned, waypoint_ids=mw.dataset.waypoint_id,
                   region=None, visited=[False] * mw.dataset.n,
                   occupied=[-1] * mw.dataset.n, world_east_max_m=100.0, cfg=cfg)


@pytest.mark.parametrize("solver", ["nearest", "random"])
def test_mission_naive_completes_and_records_solver(naive_runs, solver):
    r = naive_runs[solver]
    assert r.coverage == 1.0 and not r.meta["timed_out"]
    used = {pr.solver for pr in r.plan_rounds} - {"trivial"}
    assert used == {solver}
    assert {a.solver for a in r.assignments if a.n_real} == {solver}


@pytest.mark.parametrize("solver", ["nearest", "random"])
def test_mission_owner_sticky_across_rounds(naive_runs, solver):
    """每个 waypoint 在所有 Assignment 里只出现在同一台名下(跨截断与释放回池)。"""
    r = naive_runs[solver]
    seen = {}
    for a in r.assignments:
        for w in a.wp_ids:
            assert seen.setdefault(w, a.follower_id) == a.follower_id, (w, seen[w], a.follower_id)
    id_to_idx = {int(w): j for j, w in enumerate(r.waypoint_ids)}
    for w, f in seen.items():
        assert r.planner_owner[id_to_idx[w]] == f
        assert r.visit_by[id_to_idx[w]] == f


def test_mission_random_owner_matches_stable_hash(naive_runs):
    r = naive_runs["random"]
    for j, w in enumerate(r.waypoint_ids):
        assert r.planner_owner[j] == stable_owner(0, int(w), 2)


def test_mission_fifo_order_within_assignment(naive_runs):
    r = naive_runs["nearest"]
    id_to_idx = {int(w): j for j, w in enumerate(r.waypoint_ids)}
    for a in r.assignments:
        keys = [(r.first_seen_t_s[id_to_idx[w]], w) for w in a.wp_ids]
        assert keys == sorted(keys)


def test_first_seen_is_first_tick_inside_leader_window(naive_runs, mw):
    """spec §8.2-8:first_seen_t_s = 目标首次落入 Leader 窗口的时刻(用落盘的 Leader 位姿重建窗口)。"""
    from msim.geometry.window import get_window

    r = naive_runs["nearest"]
    cfg = MissionConfig()
    wc = mothra_window_config(look_back_m=cfg.window_look_back_m, width_m=cfg.window_width_m)
    first = np.full(mw.dataset.n, np.nan)
    for k, t in enumerate(r.t_s):
        # Pose = [x_N, y_E, psi](msim/contracts/types);同 viz.sweep_times 的重建口径
        reg = get_window(np.array([r.leader_north_m[k], r.leader_east_m[k],
                                   r.leader_psi[k]], dtype=float), wc)
        for j in np.flatnonzero(np.isnan(first)):
            if window_contains_world(reg, mw.dataset.targets_ned[j]):
                first[j] = t
    np.testing.assert_array_equal(first, r.first_seen_t_s)


def test_exact_path_untouched_by_memo_and_seed(mw):
    """exact 下 planner_seed 被忽略:两个种子逐位相同。"""
    a = run_mission(MissionConfig(planner_seed=0), mw)
    b = run_mission(MissionConfig(planner_seed=4), mw)
    np.testing.assert_array_equal(a.visit_time_s, b.visit_time_s)
    np.testing.assert_array_equal(a.follower_pos, b.follower_pos)
    assert (a.planner_owner == OWNER_NONE).all()


@pytest.fixture(scope="module")
def twophase_runs(mw):
    return {s: run_twophase(TwoPhaseConfig(base=MissionConfig(solver=s,
                                                              max_mission_time_s=40000.0)), mw)
            for s in ("nearest", "random")}


def test_twophase_nearest_is_east_split(twophase_runs, mw):
    """spec §2.1:起点 (0,0)/(0,100) ⇒ nearest 退化为 East=50 m 一刀切。钉住,防误读为 bug。"""
    r = twophase_runs["nearest"]
    east = mw.dataset.targets_ned[:, 1]
    assert np.all(r.planner_owner[east < 50.0] == 0)
    assert np.all(r.planner_owner[east > 50.0] == 1)


@pytest.mark.parametrize("solver", ["nearest", "random"])
def test_twophase_naive_assigns_every_target(twophase_runs, solver):
    r = twophase_runs[solver]
    assert sorted(j for route in r.routes for j in route) == list(range(r.n_targets))
    assert r.coverage == 1.0 and not r.meta["timed_out"]
    assert r.meta["solver"] == solver and r.n_vrp_solves == 1


def test_twophase_routes_are_fifo(twophase_runs):
    r = twophase_runs["random"]
    for route in r.routes:
        keys = [(r.first_seen_t_s[j], int(r.waypoint_ids[j])) for j in route]
        assert keys == sorted(keys)


def test_twophase_first_seen_all_in_phase1(twophase_runs):
    r = twophase_runs["nearest"]
    assert np.isfinite(r.first_seen_t_s).all()
    assert r.first_seen_t_s.max() <= r.t_survey_s + 1e-9


def test_twophase_random_owner_matches_stable_hash(twophase_runs):
    r = twophase_runs["random"]
    for j, w in enumerate(r.waypoint_ids):
        assert r.planner_owner[j] == stable_owner(0, int(w), 2)


def test_first_seen_matches_across_architectures_before_leader_first_hold(
        naive_runs, twophase_runs):
    """spec §8.2-8(2026-09-25 最终审查勘误):`first_seen_t_s` 的口径一致不是
    "② 与 first_seen_window 快照序号 × dt_s 一致"(该等价不成立,见 §2 勘误),
    而是"② 中与 ① 同定义":在 ① Leader 首次停船之前被逐拍揭示的目标,
    两架构记录的 first_seen_t_s 逐位相等(① 停船前两者的 Leader 轨迹/速度相同,
    停船后 ① 继续等待、② 无停船语义,两者才可能分叉)。
    """
    r1 = naive_runs["nearest"]
    r2 = twophase_runs["nearest"]
    hold_idx = np.flatnonzero(r1.leader_holding)
    idx = int(hold_idx[0]) if hold_idx.size else len(r1.t_s) - 1
    t_hold = r1.t_s[idx]
    mask = r1.first_seen_t_s < t_hold
    assert mask.any()
    np.testing.assert_array_equal(r1.first_seen_t_s[mask], r2.first_seen_t_s[mask])
