# -*- coding: utf-8 -*-
"""同质自適応 AUV 基线(D26)的验收测试。"""
import dataclasses

import numpy as np
import pytest

from vrpsim.contracts.adaptive import (MODE_ASCEND, MODE_DESCEND, MODE_OBSERVE,
                                       MODE_RETURN, MODE_SURVEY, AdaptiveConfig)
from vrpsim.contracts.mission import MissionConfig


def test_defaults_are_single_vehicle_and_100s_switch():
    c = AdaptiveConfig()
    assert c.n_vehicles == 1
    assert c.mode_switch_time_s == 100.0


def test_config_does_not_redeclare_any_mission_config_field():
    """"配置相同是结构保证"(D19):本类不许自立 MissionConfig 已有的字段。"""
    mission = {f.name for f in dataclasses.fields(MissionConfig)}
    mine = {f.name for f in dataclasses.fields(AdaptiveConfig)}
    overlap = (mine & mission) - {"base"}
    assert overlap == set(), f"AdaptiveConfig 重复声明了 MissionConfig 的字段:{overlap}"


def test_kinematics_are_proxied_from_base():
    base = MissionConfig(leader_speed_mps=0.7, follower_speed_mps=0.7, dwell_time_s=42.0)
    c = AdaptiveConfig(base=base)
    assert c.vehicle_speed_mps == 0.7
    assert c.dwell_time_s == 42.0
    assert c.dt_s == base.dt_s
    assert c.window_width_m == base.window_width_m


def test_rejects_bad_values():
    with pytest.raises(ValueError):
        AdaptiveConfig(n_vehicles=0)
    with pytest.raises(ValueError):
        AdaptiveConfig(mode_switch_time_s=-1.0)


def test_zero_switch_cost_is_allowed_for_sensitivity():
    """切换成本必须可以取 0 —— 那是"不罚"对照,spec 4.5 留的口子。"""
    assert AdaptiveConfig(mode_switch_time_s=0.0).mode_switch_time_s == 0.0


def test_mode_constants_are_distinct():
    modes = (MODE_SURVEY, MODE_DESCEND, MODE_OBSERVE, MODE_ASCEND, MODE_RETURN)
    assert len(set(modes)) == 5


def test_rejects_mismatched_leader_and_follower_speed():
    """同一台同质 AUV 不能有两个速度(R13)。

    Leader.step() 写死用 leader_speed_mps 推进测线,绕路阶段用
    vehicle_speed_mps(=follower_speed_mps)。两者不等会让同一台车
    沿测线一个速度、绕路另一个速度 —— 不报错、只静默偏掉结果,
    所以必须在构造时就拒绝。
    """
    with pytest.raises(ValueError, match="只有一个速度"):
        AdaptiveConfig(base=MissionConfig(leader_speed_mps=0.5,
                                          follower_speed_mps=0.7))
    # 相等则放行(默认 0.5/0.5)
    AdaptiveConfig(base=MissionConfig(leader_speed_mps=0.6,
                                      follower_speed_mps=0.6))


# ---------------- Task 6:单机运行 ----------------
from vrpsim.adaptive import AdaptiveResult, north_segments, run_adaptive
from vrpsim.world import build_mothra_world


@pytest.fixture(scope="module")
def mw():
    return build_mothra_world()


FAST = dict(dt_s=0.5, max_mission_time_s=20000.0)
# ⚠ 必须显式抬高时限:MissionConfig 默认 3600 s,而单机自適応在 mothra 上
#   粗估约 3900 s(测线 1000 + dwell 220 + 6 次绕路切换 1200 + 绕路航程 1500),
#   用默认值会让下面多个测试因超时假红。20000 s 是宽松上界,不影响任何数值。


def test_north_segments_partition_without_gap_or_overlap():
    segs = north_segments(500.0, 3)
    assert len(segs) == 3
    assert segs[0][0] == 0.0 and segs[-1][1] == 500.0
    for a, b in zip(segs, segs[1:]):
        assert a[1] == b[0]
    assert north_segments(500.0, 1) == [(0.0, 500.0)]


def test_single_vehicle_covers_everything_and_terminates(mw):
    res = run_adaptive(AdaptiveConfig(base=MissionConfig(**FAST)), mw)
    assert res.coverage == 1.0, f"漏点 {res.missed_wp_ids}"
    assert res.t_finish_s < res.cfg.max_mission_time_s
    assert np.all(res.visit_by == 0)


def test_each_excursion_charges_exactly_two_switches(mw):
    """每次绕路恰好计 2 * mode_switch_time_s。"""
    cfg = AdaptiveConfig(base=MissionConfig(**FAST), mode_switch_time_s=100.0)
    res = run_adaptive(cfg, mw)
    assert res.n_excursions >= 1
    expected = res.n_excursions * 2 * cfg.mode_switch_time_s
    # R14 后该值**精确**成立,不再需要 dt 容差 —— 收紧到 1e-9 以防漂移复发
    assert abs(res.switch_time_total_s - expected) < 1e-9


def test_zero_switch_cost_is_strictly_faster(mw):
    """切换成本 0 的对照必须更快,且绕路次数不变(几何没变)。"""
    base = MissionConfig(**FAST)
    hot = run_adaptive(AdaptiveConfig(base=base, mode_switch_time_s=100.0), mw)
    free = run_adaptive(AdaptiveConfig(base=base, mode_switch_time_s=0.0), mw)
    assert free.switch_time_total_s == 0.0
    assert free.t_finish_s < hot.t_finish_s
    assert free.n_excursions == hot.n_excursions


def test_survey_is_paused_during_excursion(mw):
    """离线期间测线位置冻结:非 MODE_SURVEY 的相邻两拍,leader_north 必须不变。"""
    res = run_adaptive(AdaptiveConfig(base=MissionConfig(**FAST)), mw)
    ln = res.leader_north_m[:, 0]          # (T, V) -> 第 0 台
    md = res.vehicle_mode[:, 0]
    off = (md != MODE_SURVEY)[:-1] & (md != MODE_SURVEY)[1:]
    assert off.any(), "整段仿真里没有出现过绕路 —— 测试没测到东西"
    assert np.allclose(np.diff(ln)[off], 0.0)


def test_returns_to_the_departure_point(mw):
    """MODE_RETURN 结束那一拍的位置必须回到离开点。

    ⚠ `arrive_radius_m` 默认 0.0,而 `_step_towards` 在一步内可达时直接
    `return goal.copy()` ⇒ 位置**精确等于**离开点,`max_return_error_m` 应恰为 0.0。
    这条断言因此是"精确返回",不是"近似返回"。"""
    res = run_adaptive(AdaptiveConfig(base=MissionConfig(**FAST)), mw)
    assert res.meta["max_return_error_m"] <= res.cfg.arrive_radius_m + 1e-9


def test_switch_cost_does_not_enter_distance(mw):
    """垂直升降不计入 2D 水平航程(spec 4.5)。"""
    base = MissionConfig(**FAST)
    hot = run_adaptive(AdaptiveConfig(base=base, mode_switch_time_s=100.0), mw)
    free = run_adaptive(AdaptiveConfig(base=base, mode_switch_time_s=0.0), mw)
    assert np.allclose(hot.per_vehicle_distance_m, free.per_vehicle_distance_m)


def test_result_round_trip(tmp_path, mw):
    from vrpsim.adaptive import load_adaptive_result, save_adaptive_result
    res = run_adaptive(AdaptiveConfig(base=MissionConfig(**FAST)), mw)
    p = str(tmp_path / "adaptive.npz")
    save_adaptive_result(res, p)
    back = load_adaptive_result(p)
    assert np.array_equal(back["visit_time_s"], res.visit_time_s)
