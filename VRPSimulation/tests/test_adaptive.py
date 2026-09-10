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


def test_zero_dwell_still_marks_targets_visited(mw):
    """dwell_time_s=0 必须仍能完成観測(R16)。

    修复前:到达那一拍设 dwell_s=0,而 `if veh.dwell_s > 0.0` 恒假 =>
    标记完成的代码路径永远进不去,22 个目标一个都标记不了,覆盖率 0%。
    这与 R14 的 timer_s 是同一种 off-by-one 模式。
    """
    base = MissionConfig(dt_s=0.5, dwell_time_s=0.0, max_mission_time_s=20000.0)
    res = run_adaptive(AdaptiveConfig(base=base, mode_switch_time_s=100.0), mw)
    assert res.coverage == 1.0, f"dwell=0 时漏点 {res.missed_wp_ids}"
    assert not res.meta.get("timed_out", False)


# ---------------- Task 7:N 台 ----------------
def test_three_vehicles_partition_targets_without_gap_or_overlap(mw):
    cfg = AdaptiveConfig(base=MissionConfig(**FAST), n_vehicles=3)
    res = run_adaptive(cfg, mw)
    assert res.coverage == 1.0, f"漏点 {res.missed_wp_ids}"
    assert set(np.unique(res.visit_by)) <= {0, 1, 2}
    # 归属由 North 段唯一决定
    segs = north_segments(mw.world.x_max_m, 3)
    for j, (n, _e) in enumerate(mw.dataset.targets_ned):
        who = int(res.visit_by[j])
        lo, hi = segs[who]
        assert lo <= n < hi or (who == 2 and n == hi)


def test_three_vehicles_finish_sooner_than_one(mw):
    """North 分段 => 探査时间 /3,总时长必须显著短于单机。"""
    base = MissionConfig(**FAST)
    one = run_adaptive(AdaptiveConfig(base=base, n_vehicles=1), mw)
    three = run_adaptive(AdaptiveConfig(base=base, n_vehicles=3), mw)
    assert three.t_finish_s < one.t_finish_s
    assert three.coverage == one.coverage == 1.0


def test_no_coordination_between_vehicles(mw):
    """无协调:每台只観測自己段内的目标,一个都不越界。"""
    cfg = AdaptiveConfig(base=MissionConfig(**FAST), n_vehicles=3)
    res = run_adaptive(cfg, mw)
    segs = north_segments(mw.world.x_max_m, 3)
    for j in range(res.n_targets):
        who = int(res.visit_by[j])
        n = float(mw.dataset.targets_ned[j, 0])
        lo, hi = segs[who]
        assert lo - 1e-9 <= n <= hi + 1e-9


def test_per_vehicle_distance_is_recorded_for_all_three(mw):
    cfg = AdaptiveConfig(base=MissionConfig(**FAST), n_vehicles=3)
    res = run_adaptive(cfg, mw)
    assert res.per_vehicle_distance_m.shape == (3,)
    assert np.all(res.per_vehicle_distance_m > 0.0)


def test_each_vehicle_surveys_only_its_own_north_segment(mw):
    """每台的测线必须**只在自己段内**,不是共享一条全场测线(R17)。

    ⚠ 这条是 Task 7 的**判别性**测试。原有的 4 条 N 台测试都测不出区别:
    一个"弱实现"(全部车共享全场测线、仅靠 `_owns` 谓词分工)能让那 4 条
    全部通过 —— 归属正确性只靠谓词就成立,与测线飞多长无关;而"三台比单台快"
    在 East=100=window_width 的退化单车道场景里,即使每台都飞满 500 m,
    只要各自只对本段目标绕路也会成立。

    判别量是**每台测线的 North 跨度**:真分段 = 全场/n,弱实现 = 全场。
    """
    n = 3
    res = run_adaptive(AdaptiveConfig(base=MissionConfig(**FAST), n_vehicles=n), mw)
    segs = north_segments(mw.world.x_max_m, n)
    expected_span = mw.world.x_max_m / n
    for i in range(n):
        ln = res.leader_north_m[:, i]
        lo, hi = segs[i]
        # 测线不得越出自己段
        assert ln.min() >= lo - 1e-6, f"车{i} 测线南越界:{ln.min():.2f} < {lo:.2f}"
        assert ln.max() <= hi + 1e-6, f"车{i} 测线北越界:{ln.max():.2f} > {hi:.2f}"
        # 且必须真的飞满自己那一段(否则是没走完,不是分段)
        assert abs((ln.max() - ln.min()) - expected_span) < 1.0, (
            f"车{i} 测线跨度 {ln.max() - ln.min():.2f} m,应约为全场/{n} = "
            f"{expected_span:.2f} m。若为 {mw.world.x_max_m:.0f} 则是共享全场测线的弱实现")
    # 起点也要偏移到各自段的南端
    assert abs(res.leader_north_m[0, 1] - segs[1][0]) < 1e-6
    assert abs(res.leader_north_m[0, 2] - segs[2][0]) < 1e-6


# ---------------- R26:負荷均衡族を第 4 类にも出す ----------------
def test_busy_time_is_per_vehicle_not_the_mission_length(mw):
    """R26:各机稼働時間 = **自分が最後に何かをした時刻**(自機の終了時刻)。

    修正前は `np.full(V, 有効区間長)` —— 3 台が逐位同じ値になり、
    `load_imbalance_time_frac` が構造的に 0.0 に落ちる。「完璧に均衡」と
    読めてしまうが、実際は先に自段を終えた機が MODE_SURVEY のまま
    (`leader.finished` ⇒ 動かない)遊んでいるだけ。第 4 类には IDLE 態が
    無いので「非 IDLE の拍数」がそのままでは使えず、**自機が最後に動いた
    /切換計時した時刻**で代用する —— これは記録配列から一意に決まる確定量
    (推定ではない)。
    """
    res = run_adaptive(AdaptiveConfig(base=MissionConfig(**FAST), n_vehicles=3), mw)
    bt = np.asarray(res.busy_time_s, dtype=float)
    assert bt.size == 3
    # 最も遅い 1 台の終了時刻 = 任務終了時刻(定義上)
    assert bt.max() == pytest.approx(res.t_finish_s, abs=2 * res.cfg.dt_s)
    assert bt.min() < bt.max() - 1.0, \
        "3 台とも同値 => 先に終わった機の遊びを引けていない(修正前の退化)"


def test_balance_keys_present_for_three_vehicles(mw):
    """N>=2 なら機間均衡は定義できる。式は `metrics_util.balance_metrics` と同一。"""
    res = run_adaptive(AdaptiveConfig(base=MissionConfig(**FAST), n_vehicles=3), mw)
    s = res.summary()
    for k in ("jain_fairness", "jain_fairness_time",
              "load_imbalance_distance_frac", "load_imbalance_time_frac"):
        assert k in s, f"{k} が出ていない"
    d = np.asarray(s["per_follower_distance_m"], dtype=float)
    assert s["load_imbalance_distance_frac"] == pytest.approx(
        (d.max() - d.min()) / d.max())
    t = np.asarray(res.busy_time_s, dtype=float)
    assert s["load_imbalance_time_frac"] == pytest.approx(
        (t.max() - t.min()) / t.max())
    assert s["max_busy_time_s"] == pytest.approx(t.max())
    # North 均等分割は目標数を均等にしない => 実際に大きく偏るはず
    assert s["load_imbalance_distance_frac"] > 0.10, \
        "偏りゼロ? North 分割が目標分布に対して均等になってしまっている"


def test_balance_keys_absent_for_single_vehicle(mw):
    """N=1 に「機間均衡」は無い。0.0 を出すと「完璧に均衡」と誤読される => キーごと出さない
    (`report.py` は欠キーを "—" と書く)。"""
    s = run_adaptive(AdaptiveConfig(base=MissionConfig(**FAST), n_vehicles=1),
                     mw).summary()
    for k in ("jain_fairness", "jain_fairness_time",
              "load_imbalance_distance_frac", "load_imbalance_time_frac"):
        assert k not in s, f"{k} が N=1 で出ている"
