"""実験3 规划器消融的受入(spec 2026-09-25-planner-ablation-design.md)。

⚠ `data/` 被 .gitignore:依赖落盘场景的测试在缺数据时 skip,不伪造通过。
"""
from __future__ import annotations

import csv
import json
import os

import numpy as np
import pytest

from vrpsim import ablation


def _load_script(name: str):
    """按路径加载 scripts/ 下的脚本(文件名以数字开头,不能当模块 import)。"""
    import importlib.util
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sd = os.path.join(root, "scripts")
    if sd not in sys.path:
        sys.path.insert(0, sd)
    spec = importlib.util.spec_from_file_location(
        name.replace(".py", "").replace(".", "_"), os.path.join(sd, name))
    mod = importlib.util.module_from_spec(spec)
    # ⚠ 必须先登记到 sys.modules 再 exec:`@dataclass` 在装饰时会去
    #   `sys.modules[cls.__module__]` 查类型,没登记就是 AttributeError。
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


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


def test_summary_script_reports_per_planner_T_and_n_and_masks_unhealthy_baseline(
        tmp_path, monkeypatch):
    """22 汇总脚本 review round 1 修复的回归:

    1) 分解表以前只报一份共用的 T(取自 NAIVE 里最后一个规划器,即 random)——
       三个规划器列其实各自的健康实例集不同,T 应各自报,连同 n(健康实例数)。
    2) 基线(③ lawnmower / ④ⁿ³)那一行覆盖率<1 或超时时,以前从没被过滤过;
       现在要跟 ① 的健康实例集一样,把基线不健康的实例也从分解里剔除。
    3) 占比不可求(分母来自缺失基线导致的 NaN,而非 |T| 过小的 None)时,
       以前会打印成 "nan%",现在要跟 T/A 一样显示 "—"。

    用 tmp_path 搭一棵假的 `logs/{ablation,arms}/<leaf>/*.csv`,monkeypatch 脚本的
    `LOGS_DIR` 与 `ablation.INSTANCES`,不依赖 288 次批跑的真实数据。
    """
    SCR = _load_script("22_summarise_planner_ablation.py")

    # 3 个落在 SCEN_ORDER 既有场景 "S0" 下的假实例(S0_seedA/B/C)。
    leaves = ["S0_seedA", "S0_seedB", "S0_seedC"]
    fake_instances = tuple(("S0", i, leaf) for i, leaf in enumerate(leaves))

    def _row(arch, planner, t_pt, t_comp, coverage=1.0, timed_out=False):
        return {"run_id": f"{arch}_{planner}", "arch": arch, "planner": planner,
                "planner_seed": 0, "scenario": arch,
                "t_per_target_s": t_pt, "t_complete_s": t_comp,
                "fleet_distance_m": 1000.0, "max_distance_m": 500.0,
                "load_imbalance_time_frac": 0.1,
                "coverage": coverage, "timed_out": timed_out}

    # vrp/exact、vrp/greedy 三个实例全部健康;
    # vrp/nearest 在 S0_seedB(L2)不健康;vrp/random 在 S0_seedA(L1)不健康 ——
    # 三个规划器因此各自对应不同的健康实例子集。
    vrp_exact = [_row("vrp", "exact", v, c) for v, c in
                zip((40.0, 42.0, 44.0), (140.0, 142.0, 144.0))]
    vrp_greedy = [_row("vrp", "greedy", v, c) for v, c in
                 zip((60.0, 64.0, 68.0), (160.0, 164.0, 168.0))]
    vrp_nearest = [_row("vrp", "nearest", v, c, coverage=cov) for v, c, cov in
                   zip((70.0, 71.0, 78.0), (170.0, 171.0, 178.0), (1.0, 0.5, 1.0))]
    vrp_random = [_row("vrp", "random", v, c, coverage=cov) for v, c, cov in
                  zip((95.0, 90.0, 99.0), (195.0, 190.0, 199.0), (0.5, 1.0, 1.0))]
    # twophase 全部健康;数值与本测试断言无关,只为让健康表 / ② / ③ 不缺格子。
    tp_exact = [_row("twophase", "exact", v, c) for v, c in
               zip((240.0, 242.0, 244.0), (340.0, 342.0, 344.0))]
    tp_greedy = [_row("twophase", "greedy", v, c) for v, c in
                zip((260.0, 264.0, 268.0), (360.0, 364.0, 368.0))]
    tp_nearest = [_row("twophase", "nearest", v, c) for v, c in
                 zip((270.0, 271.0, 278.0), (370.0, 371.0, 378.0))]
    tp_random = [_row("twophase", "random", v, c) for v, c in
                zip((295.0, 290.0, 299.0), (395.0, 390.0, 399.0))]

    ablation_fields = ["run_id", "arch", "planner", "planner_seed", "scenario",
                       "t_per_target_s", "t_complete_s", "fleet_distance_m",
                       "max_distance_m", "load_imbalance_time_frac",
                       "coverage", "timed_out"]
    arms_fields = ["run_id", "t_per_target_s", "t_complete_s", "fleet_distance_m",
                  "max_distance_m", "load_imbalance_time_frac", "coverage", "timed_out"]

    def _write(path, fieldnames, rows):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=fieldnames)
            wr.writeheader()
            wr.writerows(rows)

    for i, leaf in enumerate(leaves):
        rows = [vrp_exact[i], vrp_greedy[i], vrp_nearest[i], vrp_random[i],
                tp_exact[i], tp_greedy[i], tp_nearest[i], tp_random[i]]
        _write(str(tmp_path / "ablation" / leaf / "ablation.csv"), ablation_fields, rows)

        # ③ lawnmower:t_complete_s 全部缺失(模拟基线那一列没有该指标),
        # 且第 3 个实例(S0_seedC)覆盖率 0.5 ⇒ 不健康,须被剔除。
        lm = {"run_id": "lawnmower", "t_per_target_s": (100.0, 104.0, 110.0)[i],
              "t_complete_s": "", "fleet_distance_m": 2000.0, "max_distance_m": 800.0,
              "load_imbalance_time_frac": 0.15,
              "coverage": (1.0, 1.0, 0.5)[i], "timed_out": False}
        # ④ⁿ³:全部健康。max_distance_m 故意设为 300.0(< vrp 侧恒定的 500.0),
        # 让 T = m(④ⁿ³) − m(①,exact) < 0,覆盖修复裁决 2(a)的 "—(T<0)" 呈现分支;
        # 其余指标数值仅为让 decompose 不炸,不参与断言。
        ad = {"run_id": "adaptive_n3", "t_per_target_s": (200.0, 202.0, 204.0)[i],
              "t_complete_s": (300.0, 302.0, 304.0)[i], "fleet_distance_m": 2500.0,
              "max_distance_m": 300.0, "load_imbalance_time_frac": 0.2,
              "coverage": 1.0, "timed_out": False}
        _write(str(tmp_path / "arms" / leaf / "arms_compare.csv"), arms_fields, [lm, ad])

    monkeypatch.setattr(SCR, "LOGS_DIR", str(tmp_path))
    monkeypatch.setattr(ablation, "INSTANCES", fake_instances)

    SCR.main()
    text = (tmp_path / "planner_ablation_summary.md").read_text(encoding="utf-8")

    assert "nan%" not in text        # 修复3:占比非有限值时不许显示成 "nan%"

    # 修复1+2:`t_per_target_s` 分解表里,③ lawnmower 一行,三个规划器列的
    # T/A/P/占比/n 各不相同 —— 都各自算了自己的健康实例集,且都排除了
    # 基线不健康的 S0_seedC。
    assert "+61.0 / +40.0 / +21.0 / 34% (n=2)" in text   # greedy: {L1,L2}
    assert "+60.0 / +30.0 / +30.0 / 50% (n=1)" in text   # nearest: {L1}(L2 的 vrp/nearest 不健康)
    assert "+62.0 / +14.0 / +48.0 / 77% (n=1)" in text   # random: {L2}(L1 的 vrp/random 不健康)

    # 修复3:`t_complete_s` 分解表里,基线该列全部缺失 ⇒ T/A 显示 "—";
    # P 仍可求(只看 ① 内部两个规划器格,不依赖基线),占比显示 "—" 而非 "nan%"。
    assert "— / — / +21.0 / — (n=2)" in text
    assert "— / — / +30.0 / — (n=1)" in text
    assert "— / — / +48.0 / — (n=1)" in text

    # 修复裁决 2(a):`max_distance_m` 分解表里,④ⁿ³ 基线(300.0)比 ① exact(500.0)侧还小,
    # T = 300 − 500 = −200 < 0 ⇒ 占比列不许显示百分比,须显示 "—(T<0)"(T/A/P 绝对量仍照常打印)。
    assert "—(T<0)" in text
    assert "-200.0 / -200.0 / +0.0 / —(T<0) (n=3)" in text   # greedy: 3 个假实例全健康
    assert "-200.0 / -200.0 / +0.0 / —(T<0) (n=2)" in text   # nearest/random 各排除 1 个不健康实例

    # 修复裁决 2(d):§④ 机械判定 —— 本例 greedy/random 在全部 4 个鲁棒性指标上
    # 要么同为 wins<losses、要么同为平局(0/0),两种情形都不满足"均为 wins>losses",
    # 故全部 4 行都应判"不成立"。
    assert "## ④ §5.5 判据(机械判定)" in text
    assert "nearest 不单独作证" in text
    assert "| `t_per_target_s` | wins<losses(0/3) | wins<losses(0/2) | ① 更鲁棒:不成立 |" in text
    assert "| `fleet_distance_m` | 平(0/0) | 平(0/0) | ① 更鲁棒:不成立 |" in text
    assert "① 更鲁棒:成立" not in text

    # 修复裁决 2(b)+(c):鲁棒性表新增"配对差中位"列;表下footnote 提醒退化比对
    # 含固定开销架构(② 阶段1 探査时长)有利,须对照 §② 析因绝对量阅读。
    assert "配对差中位 D(①)−D(②)" in text
    assert "退化比口径对含与规划器无关固定开销的架构有利" in text

    # 修复裁决 3:② exact 本批次值与实验2 落盘值的比较结果写入同一条脚注,
    # 且保留既有的"约 2%(R26 ⑦)"已知上限说法;本假数据没有 arms_compare.csv 的
    # "twophase" 行(只造了 lawnmower/adaptive_n3),函数据实回报 0/0,不伪造。
    assert "本批次 ② exact 与实验2 t_complete_s 相同 0/0,最大相对差 0.00%(约 2%(R26 ⑦)为已知上限)。" in text
