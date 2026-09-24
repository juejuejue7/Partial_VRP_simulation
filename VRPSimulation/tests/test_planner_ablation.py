"""実験3 规划器消融的受入(spec 2026-09-25-planner-ablation-design.md)。

⚠ `data/` 被 .gitignore:依赖落盘场景的测试在缺数据时 skip,不伪造通过。
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from vrpsim import ablation


def test_instances_are_the_eighteen_of_experiment_2():
    leaves = [leaf for _, _, leaf in ablation.INSTANCES]
    assert len(leaves) == 18 == len(set(leaves))
    assert leaves[:3] == ["S0_seed0", "S5a_seed0", "S5b_seed0"]
    for s in ("S1", "S2", "S3"):
        assert [f"{s}_seed{k}" for k in range(5)] == [l for l in leaves if l.startswith(s + "_")]


def test_fingerprint_ignores_wall_clock(tmp_path):
    """plan_stats 第 7 列 = solve_wall_s(挂钟),必须排除;其余任何一位变了都要报。"""
    ps = np.arange(18, dtype=float).reshape(2, 9)
    a = tmp_path / "a.npz"
    np.savez(a, t_s=np.arange(3.0), plan_stats=ps,
             meta_json=np.array(json.dumps({"k": 1})))
    (tmp_path / "a_assignments.json").write_text(json.dumps(
        {"summary": {"x": 1, "solve_wall_s_mean": 0.3},
         "plan_rounds": [{"pool_size": 3, "solve_wall_s": 0.1}],
         "assignments": []}), encoding="utf-8")
    fa = ablation.mission_fingerprint(str(a))

    ps2 = ps.copy(); ps2[:, 7] += 5.0
    b = tmp_path / "b.npz"
    np.savez(b, t_s=np.arange(3.0), plan_stats=ps2,
             meta_json=np.array(json.dumps({"k": 1})), first_seen_t_s=np.zeros(2))
    (tmp_path / "b_assignments.json").write_text(json.dumps(
        {"summary": {"x": 1, "solve_wall_s_mean": 9.9},
         "plan_rounds": [{"pool_size": 3, "solve_wall_s": 7.0}],
         "assignments": []}), encoding="utf-8")
    fb = ablation.mission_fingerprint(str(b))
    assert ablation.compare_fingerprints(fa, fb) == []      # 新增键不算差异

    ps3 = ps.copy(); ps3[0, 4] += 1.0                        # pool_size 变了
    np.savez(b, t_s=np.arange(3.0), plan_stats=ps3,
             meta_json=np.array(json.dumps({"k": 1})))
    assert ablation.compare_fingerprints(fa, ablation.mission_fingerprint(str(b))) == ["plan_stats"]


def test_exact_fingerprint_fixture_covers_all_instances():
    with open(ablation.FINGERPRINT_FIXTURE, encoding="utf-8") as f:
        fx = json.load(f)
    assert sorted(fx) == sorted(leaf for _, _, leaf in ablation.INSTANCES)
    for leaf, fp in fx.items():
        assert {"visit_time_s", "plan_stats", "meta_json", "assignments_json"} <= set(fp), leaf


_DATA_OK = os.path.isdir(os.path.join(os.path.dirname(ablation.FINGERPRINT_FIXTURE),
                                      "..", "..", "data", "scenarios", "synth", "S5b"))


@pytest.mark.skipif(not _DATA_OK, reason="data/ 未落盘(.gitignore)")
@pytest.mark.parametrize("spec_id,leaf", [("S5b", "S5b_seed0"), ("S0", "S0_seed0")])
def test_exact_bitwise_matches_experiment_2(tmp_path, spec_id, leaf):
    """spec §6.1 硬性:① exact 与实验2 落盘逐位相同(18 实例全量在脚本 21 里验)。"""
    from vrpsim.contracts.mission import MissionConfig
    from vrpsim.mission import run_mission, save_result

    with open(ablation.FINGERPRINT_FIXTURE, encoding="utf-8") as f:
        base = json.load(f)[leaf]
    res = run_mission(MissionConfig(max_mission_time_s=40000.0),
                      ablation.load_instance_world(spec_id, 0))
    p = str(tmp_path / "mission.npz")
    save_result(res, p)
    assert ablation.compare_fingerprints(base, ablation.mission_fingerprint(p)) == []


def test_run_grid_counts():
    g = ablation.run_grid(("exact", "greedy", "nearest", "random"), (0, 1, 2, 3, 4))
    assert len(g) == 16                          # 每架构 3 + 5
    assert len(g) * len(ablation.INSTANCES) == 288
    assert ("vrp", "random", 4) in g and ("twophase", "exact", 0) in g
    assert all(s == 0 for _, p, s in g if p != "random")


def test_decompose_identity_and_share():
    d = ablation.decompose(100.0, 40.0, 70.0, fraction=False)
    assert (d.total, d.arch, d.planner) == (60.0, 30.0, 30.0)
    assert d.arch + d.planner == d.total and d.share == 0.5


def test_decompose_threshold_relative_5pct():
    assert ablation.decompose(41.9, 40.0, 41.0, fraction=False).share is None   # |T|=1.9 < 2.0
    assert ablation.decompose(42.1, 40.0, 41.0, fraction=False).share is not None


def test_decompose_threshold_fraction_1pp():
    assert ablation.decompose(0.015, 0.006, 0.01, fraction=True).share is None  # 0.9 pp
    assert ablation.decompose(0.020, 0.006, 0.01, fraction=True).share is not None


def test_decompose_negative_arch_not_clipped():
    d = ablation.decompose(50.0, 40.0, 60.0, fraction=False)
    assert d.arch == -10.0 and d.share == 2.0


def test_factorial_hand_example():
    f = ablation.factorial(m1_exact=30.0, m1_p=36.0, m2_exact=50.0, m2_p=70.0)
    assert f == {"arch_main": 0.5 * (20.0 + 34.0),
                 "planner_main": 0.5 * (6.0 + 20.0),
                 "interaction": 20.0 - 6.0}


def test_sign_test_known_case():
    r = ablation.sign_test([1.0] * 9 + [2.0, 5.0], [2.0] * 9 + [1.0, 5.0])
    assert (r["wins"], r["losses"], r["ties"]) == (9, 1, 1)
    assert abs(r["p_value"] - 0.021484375) < 1e-12       # 双侧 binom(9;10,0.5)
    assert ablation.sign_test([1.0], [1.0])["p_value"] == 1.0
