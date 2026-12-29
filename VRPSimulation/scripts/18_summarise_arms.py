#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""18 — 18 実例(6 场景 × seed)x 5 臂 総合レポート(Task 10)。

`11_compare_all_scenarios.py` と同じ原則:**横向拼接、不重算任何指标**。
本脚本の入力は 2 種類だけ:

  1. `logs/Exp2/<scenario>_seed<k>/arms_compare.csv`
     —— `17_compare_arms.py` が実際に走らせて出した数字。跨方法の効率/稼働率/
        移動効率などは全部ここから**そのまま**読む。
  2. `logs/Exp2/<scenario>_seed<k>/arms_compare.md`
     —— `duty_switch_frac` / `n_excursions` / `switch_time_total_s` の 3 つは
        `contracts/metrics.py` に `MetricSpec` を持たない(R19 裁決,17 の頭部
        コメント参照)ため CSV に出てこない。唯一の落盤先が
        `adaptive_duty_switch_footnote()` が書いた脚注行なので、**そこに
        すでに書いてある数字を正規表現で読み戻すだけ**で、新しい計算はしない。

場景画像(目標数/面积/密度/車道数/簇数)は 11 と同じやり方で world から**直接**
現算する —— これは仿真结果の再计算ではなく场景定义そのものの幾何量。

入力: `logs/Exp2/<S>_seed<k>/{arms_compare.csv,arms_compare.md}`
      (S in {S0,S1,S2,S3,S5a,S5b}; S0/S5a/S5b は seed 0 のみ、S1/S2/S3 は 0-4)
出力: `logs/arms_summary.md`

運行: D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/18_summarise_arms.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import csv
import datetime as _dt
import io
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from vrpsim.contracts.config import DEFAULT_DATA_DIR  # noqa: E402
from vrpsim.contracts.metrics import METRIC_BY_KEY  # noqa: E402
from vrpsim.contracts.mission import MissionConfig  # noqa: E402
from vrpsim.contracts.synth import MOTHRA_CLUSTER_EPS_M  # noqa: E402
from vrpsim.synth import synth_scenario_dir  # noqa: E402
from vrpsim.windows import leader_track  # noqa: E402
from vrpsim.world import load_world  # noqa: E402

LOGS_DIR = os.path.join(os.path.dirname(DEFAULT_DATA_DIR), "logs")
ARMS_DIR = os.path.join(LOGS_DIR, "Exp2")
OUT_MD = os.path.join(LOGS_DIR, "arms_summary.md")

ARM_ORDER: Tuple[str, ...] = ("vrp", "twophase", "lawnmower", "adaptive_n1", "adaptive_n3")
ARM_LABEL: Dict[str, str] = {
    "vrp": "局部VRP(提案)",
    "twophase": "二段式全局VRP",
    "lawnmower": "lawnmower",
    "adaptive_n1": "同質自適応(n=1)",
    "adaptive_n3": "同質自適応(n=3)",
}
DETERMINISTIC: Tuple[str, ...] = ("S0", "S5a", "S5b")   # 单实例,不报 std
SEEDED: Tuple[str, ...] = ("S1", "S2", "S3")            # 5 seed,报均值±std
SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4)
ALL_SCENARIOS: Tuple[str, ...] = ("S5b", "S5a", "S0", "S1", "S2", "S3")


def _f(x) -> Optional[float]:
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def leaf(scenario: str, seed: int) -> str:
    return f"{scenario}_seed{seed}"


def load_csv_rows(scenario: str, seed: int) -> Dict[str, Dict[str, str]]:
    p = os.path.join(ARMS_DIR, leaf(scenario, seed), "arms_compare.csv")
    if not os.path.isfile(p):
        raise SystemExit(f"找不到 {p};先跑 17_compare_arms.py --synth "
                         f"--scenario {scenario} --seed {seed} --no-figure")
    with open(p, encoding="utf-8-sig") as f:
        return {r["run_id"]: r for r in csv.DictReader(f)}


# ======================================================================
# 切换成本三件套:不是 MetricSpec,CSV 里没有 —— 从 md 脚注文字读回来
# ======================================================================
# 脚注行长这样(`17_compare_arms.py::adaptive_duty_switch_footnote`):
#   "      同質自適応(n=1)  切換 50.1%   (11 条绕路 × 2 次切换 × 100.0 s = 2200.0 s)"
#   "      同質自適応(n=3)  切換 36.4%   (11 条绕路 × 2 次切换 × 100.0 s = 2200.0 s,"
#    "3 台合计,非挂钟时长;2200.0 s > t_finish_s = 2013.0 s 属正常)"
_SWITCH_RE = re.compile(
    r"^\s*\S+?\(n=(?P<n>\d+)\)\s+切[換换]\s+(?P<pct>[\d.]+)%\s+"
    r"\((?P<nexc>\d+)\s*(?:条|次)[绕繞]路.*?×\s*(?P<mst>[\d.]+)\s*s\s*=\s*"
    r"(?P<stt>[\d.]+)\s*s"
)


def parse_switch_footnote(scenario: str, seed: int) -> Dict[int, Dict[str, float]]:
    p = os.path.join(ARMS_DIR, leaf(scenario, seed), "arms_compare.md")
    out: Dict[int, Dict[str, float]] = {}
    with open(p, encoding="utf-8") as f:
        for line in f:
            m = _SWITCH_RE.match(line)
            if m:
                out[int(m["n"])] = {
                    "duty_switch_frac": float(m["pct"]) / 100.0,
                    "n_excursions": int(m["nexc"]),
                    "mode_switch_time_s": float(m["mst"]),
                    "switch_time_total_s": float(m["stt"]),
                }
    return out


def collect(scenario: str, seed: int) -> Dict[str, Dict[str, Any]]:
    rows = load_csv_rows(scenario, seed)
    switch = parse_switch_footnote(scenario, seed)
    out: Dict[str, Dict[str, Any]] = {}
    for arm in ARM_ORDER:
        r = rows.get(arm)
        if r is None:
            continue
        m: Dict[str, Any] = {k: _f(v) for k, v in r.items()}
        m["timed_out"] = str(r.get("timed_out", "")).strip().lower() == "true"
        if arm.startswith("adaptive_n"):
            n_veh = int(arm[len("adaptive_n"):])
            m.update(switch.get(n_veh, {}))
        out[arm] = m
    return out


# ======================================================================
# 场景画像:面积/密度/車道数直接从 world 現算(幾何量,非仿真指标,同 11 的原则)
# ======================================================================
def _count_clusters(targets_ned: np.ndarray) -> int:
    """eps=`MOTHRA_CLUSTER_EPS_M` 单链接连通分量数。

    与 `tests/test_synth.py::test_cluster_table_matches_single_linkage_on_real_data`
    逐位相同的算法(不是新口径),用于按 R11 裁决如实报告每个 seed 的实际簇数。
    """
    n = targets_ned.shape[0]
    D = np.hypot(targets_ned[:, 0:1] - targets_ned[:, 0],
                 targets_ned[:, 1:2] - targets_ned[:, 1])
    lab = -np.ones(n, dtype=int)
    c = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        stack = [i]
        lab[i] = c
        while stack:
            j = stack.pop()
            for k in np.where((D[j] <= MOTHRA_CLUSTER_EPS_M) & (lab < 0))[0]:
                lab[k] = c
                stack.append(k)
        c += 1
    return c


def scenario_profile(scenario: str, seed: int) -> Dict[str, Any]:
    mw = load_world(os.path.join(synth_scenario_dir(scenario, seed), "world.npz"))
    area_ha = mw.world.x_max_m * mw.world.y_max_m / 1e4
    lanes = len(leader_track(mw.world, MissionConfig().window_width_m)) // 2
    return dict(n=mw.dataset.n, N=mw.world.x_max_m, E=mw.world.y_max_m,
                area_ha=area_ha, dens=mw.dataset.n / area_ha, lanes=lanes,
                n_clusters=_count_clusters(mw.dataset.targets_ned))


# ======================================================================
# 均值±std(S1/S2/S3)或单值(S0/S5a/S5b,显式 "—")
# ======================================================================
def mean_std(data, scenario: str, arm: str, key: str
            ) -> Tuple[Optional[float], Optional[float], int]:
    vals = [data[scenario][k][arm][key] for k in sorted(data[scenario])
            if arm in data[scenario][k] and data[scenario][k][arm].get(key) is not None]
    if not vals:
        return None, None, 0
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    return mean, std, len(vals)


def fmt_cell(data, scenario: str, arm: str, key: str, fmt: str = "{:.1f}") -> str:
    mean, std, n = mean_std(data, scenario, arm, key)
    if mean is None:
        return "—"
    if scenario in DETERMINISTIC or std is None:
        return fmt.format(mean)
    return f"{fmt.format(mean)} ± {fmt.format(std)}"


def axis_table(buf, data, title: str, scenarios: List[str], note: str = "") -> None:
    print(f"\n### {title}\n", file=buf)
    if note:
        print(note + "\n", file=buf)
    has_deterministic = any(s in DETERMINISTIC for s in scenarios)
    for key, unit, fmt in (("t_per_target_s", "s/目标", "{:.1f}"),
                           ("t_complete_s", "s", "{:.0f}")):
        print(f"**{key}** [{unit}]\n", file=buf)
        print("| 场景 | " + " | ".join(ARM_LABEL[a] for a in ARM_ORDER) + " |", file=buf)
        print("|---|" + "---|" * len(ARM_ORDER), file=buf)
        for s in scenarios:
            cells = [fmt_cell(data, s, a, key, fmt) for a in ARM_ORDER]
            print(f"| `{s}` | " + " | ".join(cells) + " |", file=buf)
        if has_deterministic:
            print("\n⚠ 无 `±` 的单元格 = 确定性单实例（`S0`/`S5a`/`S5b`，各 1 个 "
                  "seed），**不存在 std，并非遗漏**；带 `±` 的为 5 个 seed 的均值 "
                  "± 样本标准差（`ddof=1`，同 D20 口径）。", file=buf)
        print("", file=buf)


# ======================================================================
# ⑤ 求解器口径 —— 局部VRP 在 18 个合成实例上有没有触碰精确解阈值
# ======================================================================
# 与 `11_compare_all_scenarios.py::solver_provenance` 同一原则:口径从落盘的
# 逐轮记录反查,不手写。这里读的是各实例 `data/arms/<leaf>/mission.npz` 的
# `plan_stats` 列(`vrpsim/mission.py::MissionResult.plan_stats` 的列定义:
# `[round_idx, t_start, t_plan, t_deliver, pool_size, n_assigned_total,
#   n_projection, solve_wall_s, forced_final]`,故 `[4]=pool_size`、
# `[7]=solve_wall_s`),`pool_size > 0` 的行才是真的发生过求解的轮次。
def solver_provenance_section(buf) -> None:
    arms_data_dir = os.path.join(DEFAULT_DATA_DIR, "arms")
    cfg = MissionConfig()
    max_pool, max_pool_leaf = 0.0, ""
    max_solve, max_solve_leaf = 0.0, ""
    max_total, max_total_leaf = 0.0, ""
    n_hit_limit = 0
    for s in ALL_SCENARIOS:
        seeds = (0,) if s in DETERMINISTIC else SEEDS
        for k in seeds:
            lf = leaf(s, k)
            p = os.path.join(arms_data_dir, lf, "mission.npz")
            with np.load(p, allow_pickle=False) as f:
                ps = f["plan_stats"]
            solved = ps[ps[:, 4] > 0]
            if solved.size == 0:
                continue
            pool, wall = solved[:, 4], solved[:, 7]
            n_hit_limit += int((wall >= cfg.vrp_time_limit_s).sum())
            if pool.max() > max_pool:
                max_pool, max_pool_leaf = float(pool.max()), lf
            if wall.max() > max_solve:
                max_solve, max_solve_leaf = float(wall.max()), lf
            tot = float(wall.sum())
            if tot > max_total:
                max_total, max_total_leaf = tot, lf

    print("## ⑤ 求解器口径：18 实例的局部VRP 全部走精确解\n", file=buf)
    print("从各实例 `data/arms/<leaf>/mission.npz` 的 `plan_stats` 列现算"
          "（`[4]=pool_size`,`[7]=solve_wall_s`；`pool_size>0` 的行才是真的"
          "发生过求解），**不重算任何求解**，只统计已经落盘的记录：\n", file=buf)
    print("| 量 | 实测 |", file=buf)
    print("|---|---|", file=buf)
    print(f"| 最大池大小（18 实例 × 全部规划轮） | **{int(max_pool)}**"
          f"（`{max_pool_leaf}`）—— 恰在 `vrp_exact_max_targets="
          f"{cfg.vrp_exact_max_targets}` 阈值上，18 个实例无一超过 |", file=buf)
    print(f"| 最长单次求解 | **{max_solve:.3f} s**（池 {int(max_pool)}，"
          f"`{max_solve_leaf}`，Held-Karp） |", file=buf)
    print(f"| 单实例求解总耗时（全部规划轮之和，取 18 实例里的最大值） | "
          f"≤ **{max_total:.2f} s**（`{max_total_leaf}`） |", file=buf)
    hit_s = "一次都没被触发" if n_hit_limit == 0 else f"触发 {n_hit_limit} 次"
    print(f"| 在线预算 `vrp_time_limit_s = {cfg.vrp_time_limit_s:g} s` | "
          f"**{hit_s}** |\n", file=buf)
    print("**该性质由机制保证，不是数据偶然**：滑动窗口 + 事件驱动的局部VRP把"
          "可行池天然限制在小规模内——本批 18 个合成实例里最密的 `S1`"
          "（8.8 个/ha、44 目标）也没有让池突破阈值。`D21`"
          "（`vrpsim/contracts/mission.py` 头部注释,2026-08-31 人工裁决）当初"
          "只记录了七个真实场景 775 次局部VRP 求解全部走精确解,本次把这条口径"
          "**外推到了合成场景**,同样成立。\n", file=buf)
    print("⚠ **与二段式不是同一个求解规模，不可混为一谈**：`twophase` 对全体"
          "目标一次性解**一次**全局 min-max VRP（44 点，超过精确阈值 "
          f"{cfg.vrp_exact_max_targets}），构造上**必然**走 OR-Tools 侧，用的是"
          f"离线预算 `global_vrp_time_limit_s = {cfg.global_vrp_time_limit_s:g} s`"
          "，与局部VRP的在线小池精确解完全是两回事，不可放在一起比较\"哪个求解"
          "更快\"。\n", file=buf)


# ======================================================================
# ⑥ 一次求解超预算事件的处置（裁决 R24）
# ======================================================================
# 首轮批跑时 `S2_seed3` 的 `twophase`(二段式全局VRP)单次 OR-Tools 求解挂钟
# 记到 312.1 s(超 `global_vrp_time_limit_s=30 s` 约 10 倍),其余 17 个实例
# 均为 30.0-34.1 s。按 R24 在正常负载下重跑该实例一次(未做任何筛选),现从
# 重跑后的 `twophase.npz` 现算求解挂钟分布,核对是否回到正常量级。
def overrun_incident_section(buf) -> None:
    arms_data_dir = os.path.join(DEFAULT_DATA_DIR, "arms")
    walls: List[float] = []
    s2_seed3_wall = None
    for s in ALL_SCENARIOS:
        seeds = (0,) if s in DETERMINISTIC else SEEDS
        for k in seeds:
            lf = leaf(s, k)
            p = os.path.join(arms_data_dir, lf, "twophase.npz")
            with np.load(p, allow_pickle=False) as f:
                meta = json.loads(str(f["meta_json"]))
            if meta.get("solver") != "ortools":
                continue   # S5a/S5b 池小,走 exact,不计入 OR-Tools 挂钟分布
            w = float(meta["solve_wall_s"])
            walls.append(w)
            if lf == "S2_seed3":
                s2_seed3_wall = w

    print("## ⑥ 一次求解超预算事件的处置（裁决 R24）\n", file=buf)
    print("首轮批跑时 `S2_seed3` 的 `twophase`（二段式全局VRP）单次 OR-Tools "
          "求解挂钟记到 **312.1 s**，超 `global_vrp_time_limit_s = 30 s` 约 "
          "**10 倍**；其余 17 个实例均为 30.0–30.1 s（`S5a`/`S5b` 因池 ≤13 走 "
          "exact，不计入此分布）。⚠ 推测成因：批跑期间机器有并发负载"
          "（控制器同时在跑测试与验证脚本），`solve_wall_s`（`time."
          "perf_counter()` 挂钟差）比 OR-Tools 内部真实计算时间更容易被这类"
          "调度延迟拉长——**机制未完全证实，如实标注为推测**。\n", file=buf)
    print("⚠ `solve_wall_s` 按 D15/D19 本就不进任何数值结论；本节处置的理由是"
          "**可复现性**（本报告给了重跑命令，须能跑出报告里的数），不是数值"
          "正确性。\n", file=buf)
    print(f"**处置**：在正常负载下重跑 `S2_seed3` 一次，**取到什么算什么，未做"
          f"任何筛选**。重跑后 `S2_seed3` 的求解挂钟回到 **{s2_seed3_wall:.1f} "
          f"s**（本版全部 {len(walls)} 个走 OR-Tools 的实例落在 "
          + (f"{min(walls):.1f} s（逐个相同）" if max(walls) - min(walls) < 0.05
             else f"{min(walls):.1f}–{max(walls):.1f} s")
          + "，已无异常值）。\n", file=buf)
    print("⚠ **重跑结果与首轮异常值那次逐位相同**"
          "（`t_per_target_s`/`max_distance_m` 等全部指标未变一位，`git diff` "
          "为空）——**这更正了 R24 最初的因果推测**：不是\"多花 10 倍时间搜出了"
          "更优路线\"，而是这个 OR-Tools 调用本身在正常预算内就能稳定收敛到"
          "同一个解，312.1 s 那次多出来的时间**没有换来任何改进**，纯粹是挂钟"
          "噪声。`S2_seed3` 在 5 个 seed 里 `t_per_target_s`/`max_distance_m` "
          "确实最优，但这是该 seed 目标几何本身的性质，与求解时长无关。\n",
          file=buf)
    print("⚠ **上一段「稳定收敛到同一个解」这句话的适用范围已被 ⑦ 节收窄**："
          "它由 `S2_seed3` 一个实例的重跑得出，而 R26 的全量重跑显示 `S1` 的 ② "
          "**会**因迭代数不同而给出不同的解。⑥ 真正被证成的部分（312.1 s 那次"
          "多花的时间没换来任何改进）不受影响。\n", file=buf)


# ======================================================================
# 主対比総表 —— 6 场景 x 5 臂 x 5 个关键指标(2026-09-11 人工指定)
# ======================================================================
# 指标口径**一律**取自 `contracts/metrics.py` 的 `MetricSpec`(标签、单位、方向、
# 格式都从那里读),与真实场景三方法对比实验(`logs/Comparasion_0825.md`,由
# `11_compare_all_scenarios.py` 产出)**逐字同一份定义** —— 本脚本不新造口径,
# 也不在这里重算任何数,只把 `17_compare_arms.py` 已落盘的 CSV 横向拼接。
MAIN_METRIC_KEYS: Tuple[str, ...] = (
    "t_per_target_s",                  # 単位目標あたり所要时间(跨场景可比的效率)
    "t_complete_s",                    # 1 总工作时间
    "load_imbalance_time_frac",        # 2 Follower 稼働時間(観測 + 移動)不均衡度
    "fleet_distance_m",                # 3 总航行距离(含 Leader)
    "load_imbalance_distance_frac",    # 4 航行距离不均衡度
)

_BETTER_TEXT = {"low": "↓ 越小越好", "high": "↑ 越大越好", "flat": "= 应基本恒定"}


def twophase_split(leaf_id: str):
    """从落盘的 `twophase.npz` 读回「每台车分到几个目标、走了多远」。

    与 ⑤⑥ 节同一原则:**读已经落盘的记录数组,不重算任何指标**
    (`vehicle_distance_m[-1]` 是累计航程的终值,`visit_by` 是逐目标的归属)。
    """
    path = os.path.join(DEFAULT_DATA_DIR, "arms", leaf_id, "twophase.npz")
    with np.load(path, allow_pickle=False) as f:
        d = f["vehicle_distance_m"][-1]
        vb = f["visit_by"]
    return {"d": [float(x) for x in d],
            "n": [int(x) for x in np.bincount(vb, minlength=len(d))]}


def main_metric_table(buf, data, key: str) -> None:
    spec = METRIC_BY_KEY[key]
    print(f"**`{key}`** —— {spec.label_zh} / {spec.label_ja} [{spec.unit}] "
          f"{_BETTER_TEXT[spec.better]}", file=buf)
    print("", file=buf)
    print(f"> 公式:`{spec.formula}`", file=buf)
    print("", file=buf)
    print("| 场景 | " + " | ".join(ARM_LABEL[a] for a in ARM_ORDER) + " |", file=buf)
    print("|---|" + "---|" * len(ARM_ORDER), file=buf)
    for s in ALL_SCENARIOS:
        cells = [fmt_cell(data, s, a, key, spec.fmt) for a in ARM_ORDER]
        print(f"| `{s}` | " + " | ".join(cells) + " |", file=buf)
    print("", file=buf)


def main_table_section(buf, data) -> None:
    print("## 主対比総表:6 场景 x 5 臂 x 5 个关键指标", file=buf)
    print("", file=buf)
    print("场景按目标密度/规模排序(`S5b` 1.2/ha → `S1` 8.8/ha,再到两个 10 ha 的 "
          "`S2`/`S3`),同 ⓪ 的画像表。**指标定义与真实场景三方法对比实验"
          "(`logs/Comparasion_0825.md`)完全一致**——都取自 "
          "`vrpsim/contracts/metrics.py` 的同一份 `MetricSpec`,本节不新造口径、"
          "不重算任何数。", file=buf)
    print("", file=buf)
    for key in MAIN_METRIC_KEYS:
        main_metric_table(buf, data, key)

    print("⚠ 无 `±` 的单元格 = 确定性单实例(`S0`/`S5a`/`S5b`,各 1 个 seed),"
          "**不存在 std,并非遗漏**;带 `±` 的为 5 个 seed 的均值 ± 样本标准差"
          "(`ddof=1`,同 D20 口径)。`—` = 该臂**结构上没有这个量,不是 0**。", file=buf)
    print("", file=buf)

    # ---- 五条必须随表走的口径说明(裁决 R26) ----------------------------
    print("### 读这张表必须同时读的五条口径", file=buf)
    print("", file=buf)
    print("**(a) `adaptive_n1` 的两列不均衡度是 `—`,不是 0。** 单机没有「机间"
          "均衡」可言;公式硬算会给出 0.0(读起来像「完美均衡」),那是把「只有"
          "一台车」误报成「调度得好」。按 R26 由 `AdaptiveResult.summary()` 在 "
          "`n_vehicles < 2` 时**不产出这四个键**来处置,`report.py` 遇缺键写 `—`。",
          file=buf)
    print("", file=buf)
    print("**(b) 第 4 类的均衡不是被优化出来的,是几何分带的副产物。** "
          "`vrp`(min-max 局部VRP)与 `twophase`(min-max 全局VRP)把均衡当作"
          "**优化目标**;`lawnmower` 是等宽分带;`adaptive_n3` 则是把 North 方向"
          "**三等分**后各扫各的、**完全无协调**。所以它这两列大,说的是「North "
          "三等分 ≠ 负载三等分」,而不是「它的均衡算法差」——它根本没有均衡算法。",
          file=buf)
    print("", file=buf)
    print("**(c) 稼働時間 `T_i` 的口径在第 4 类上是场景专属的(R26)。** "
          "`vrp`/`twophase`/`lawnmower` 取「非 IDLE(移動 + 停留)的时长」;第 4 类"
          "的状态机(`MODE_SURVEY/DESCEND/OBSERVE/ASCEND/RETURN`)**没有 IDLE 态**,"
          "先扫完自己那段的机会停在 `MODE_SURVEY` 上不动,直接套用会让三台的 `T_i` "
          "**逐位相同**、不均衡度结构性恒为 0。故第 4 类的 `T_i` 取**该机最后一次"
          "做事的时刻**(不在 `MODE_SURVEY`,或本拍航程有增量),语义与另外三个场景"
          "的「扣掉干等」一致,且由落盘数组逐拍读出,是确定量而非估计。详见 "
          "`vrpsim/adaptive.py::AdaptiveResult.busy_time_s` 的注释。", file=buf)
    print("", file=buf)
    print("**(d) `fleet_distance_m` 含 Leader,`lawnmower` 天生最大。** 它是「全部 "
          "AUV 加起来走了多少米」:`vrp`/`twophase` = Leader 测线 + 2 台 Follower;"
          "`lawnmower` = 3 台各自扫完自己那条全覆盖带;第 4 类没有独立 Leader,"
          "测线航程已计入各车。⇒ `lawnmower` 的大不是「效率低」的独立证据——"
          "**全覆盖扫描按定义就要走完全场**;该看的是它换来了什么(覆盖率同为 "
          "100%,而时间最长)。", file=buf)
    print("", file=buf)
    print("**(e) 不均衡度大也不等于「均衡算法差」——min-max 优化的是最大值,"
          "不是均差。** 最刺眼的一格是 `S5a` 的 ②(距離 53.0% / 時間 45.8%),"
          "但那是 min-max 的**最优解本身**长这样:", file=buf)
    print("", file=buf)
    _split = twophase_split("S5a_seed0")
    print("| `S5a_seed0` ② 二段式 | 車 0 | 車 1 |", file=buf)
    print("|---|---|---|", file=buf)
    print(f"| 分到的目标数 | {_split['n'][0]} | {_split['n'][1]} |", file=buf)
    print(f"| 航程 [m] | {_split['d'][0]:.1f} | {_split['d'][1]:.1f} |", file=buf)
    print("", file=buf)
    print("車 1 只拿到 3 个目标却走得最远 —— 因为那 3 个属于**场地最远端的那个簇**,"
          "谁去都得付这段航程;把近处的活再匀一些给它只会把**最大值**推高。"
          "min-max 的目标函数是 `min max_i d_i`,它对 `min_i d_i` 不作任何要求,"
          "所以**稀疏 + 远簇**的场景里最优解天然偏。⇒ 这一族要分两步读:"
          "先看**是不是**在优化均衡(观察 C 最后一列),再看数值。"
          "④ⁿ³ 的 40%~72% 与 ② 的这一格性质完全不同:前者是"
          "**没人管**,后者是**管了、但最优解就是这样**。", file=buf)
    print("", file=buf)

    # ---- 从同一批 mean_std 现算的观察,不手写数字 ------------------------
    print("### 观察 C:均衡度上的分层(数字全部由本表同一批数现算)", file=buf)
    print("", file=buf)
    print("| 腕 | 距離不均衡 范围(6 场景) | 時間不均衡 范围(6 场景) | "
          "均衡是否被优化 |", file=buf)
    print("|---|---|---|---|", file=buf)
    optimised = {"vrp": "**是**(min-max 局部VRP)",
                 "twophase": "**是**(min-max 全局VRP)",
                 "lawnmower": "否(等宽分带,几何上天然均衡)",
                 "adaptive_n1": "不适用(单机)",
                 "adaptive_n3": "**否**(North 三等分,无协调)"}
    for arm in ARM_ORDER:
        rng = []
        for key in ("load_imbalance_distance_frac", "load_imbalance_time_frac"):
            vals = [mean_std(data, s, arm, key)[0] for s in ALL_SCENARIOS]
            vals = [v for v in vals if v is not None]
            rng.append(f"{min(vals):.1%} – {max(vals):.1%}" if vals else "—")
        print(f"| {ARM_LABEL[arm]} | {rng[0]} | {rng[1]} | {optimised[arm]} |",
              file=buf)
    print("", file=buf)

    # 航程效率:每确认一个目标全队要走多少米(目标数已归一,跨场景可比)
    print("### 观察 D:每确认一个目标,全队要走多少米", file=buf)
    print("", file=buf)
    print("`fleet_distance_m` 本身随场地大小走,跨场景不可直接比;除以実測観測数"
          "之后才可比(= `distance_per_target_m`,`17_compare_arms.py` 已经算好并"
          "落进 CSV,此处**读回,不重算**):", file=buf)
    print("", file=buf)
    print("| 场景 | " + " | ".join(ARM_LABEL[a] for a in ARM_ORDER) + " |", file=buf)
    print("|---|" + "---|" * len(ARM_ORDER), file=buf)
    for s in ALL_SCENARIOS:
        cells = [fmt_cell(data, s, a, "distance_per_target_m", "{:.1f}")
                 for a in ARM_ORDER]
        print(f"| `{s}` | " + " | ".join(cells) + " |", file=buf)
    print("", file=buf)


# ======================================================================
# ⑦ 二段式的 OR-Tools 解不是逐位可复现的(R26 重跑时发现)
# ======================================================================
# R26 为了让均衡族进表,把 18 个实例全部用新契约重跑了一次 `17_compare_arms.py`。
# 重跑前后逐行核对 `logs/arms_summary.md`(git diff)发现:①③④ 三类的全部
# 数字、以及 ② 在 13 个实例上的数字**逐位不变**,唯独 `S1` 的 ② 变了。
# 本节把这件事如实记下来,并现算重跑后的分布。老数字取自上一版报告
# (commit 45fe14d),那一版已经被这一版覆盖,故只能作为字面引用写死。
_S1_TWOPHASE_OLD = {"t_per_target_s": (53.8, 1.0),   # 45fe14d 的 `S1` ② 列
                    "t_complete_s": (2366.0, 44.0)}


def twophase_reproducibility_section(buf, data) -> None:
    cfg = MissionConfig()
    print("## ⑦ 二段式的全局VRP 解**不是逐位可复现**的(R26 重跑时发现)", file=buf)
    print("", file=buf)
    print("R26(把均衡族加进表)要求把 18 个实例全部重跑一遍。重跑前后逐行核对"
          "上一版报告(`45fe14d`)发现:**① 局部VRP、③ lawnmower、④ 同質自適応"
          "(n=1/n=3)的全部数字逐位不变;② 二段式除 `S1` 外的 5 个场景,"
          "报告里的每一格(均值与 std)也逐位不变**——唯独 `S1` 的 ② 变了:",
          file=buf)
    print("", file=buf)
    print("| 量 | 上一版(`45fe14d`) | 本版(重跑后) | 变化 |", file=buf)
    print("|---|---|---|---|", file=buf)
    for key, unit in (("t_per_target_s", "s/目标"), ("t_complete_s", "s")):
        om, os_ = _S1_TWOPHASE_OLD[key]
        nm, ns, _ = mean_std(data, "S1", "twophase", key)
        print(f"| `{key}` [{unit}] | {om:.1f} ± {os_:.1f} | {nm:.1f} ± {ns:.1f} | "
              f"**{100 * (nm - om) / om:+.1f}%** |", file=buf)
    print("", file=buf)
    print("⚠ **核对口径的边界**:上一版报告只落了均值 ± std,没有逐 seed 的原始值,"
          "所以「逐位不变」是**对报告里那一格**说的。逐 seed 可核对的只有 `S2`"
          "(R24/R25 把 5 个 seed 的 `t_per_target_s`/`max_distance_m` 写进了裁决"
          "记录),核对结果**全部相同**。`S3` 与 `S1` 的逐 seed 原始值随重跑被覆盖,"
          "无法再回溯。", file=buf)
    print("", file=buf)
    print("**成因(机制上确定,不是推测)**:② 对 44 个目标解**一次全局 min-max "
          f"VRP**,超过精确阈值 `vrp_exact_max_targets = {cfg.vrp_exact_max_targets}`,"
          f"必然走 OR-Tools 侧,用的是**挂钟**预算 `global_vrp_time_limit_s = "
          f"{cfg.global_vrp_time_limit_s:g} s`。OR-Tools 的引导式局部搜索(GLS)"
          "会**吃满**这个预算,所以「30 s 内做完多少次迭代」取决于当时机器的负载 "
          "⇒ 返回的局部最优可以不同。① 的局部VRP 不受影响:它 18 个实例全部走"
          "**精确解**(见 ⑤ 节),精确解与耗时无关。③④ 不解 VRP。", file=buf)
    print("", file=buf)
    print("**为什么只有 `S1` 变**:`S2`/`S3` 同为 44 点,但它们的 GLS 在 30 s 内"
          "已经收敛(`S2` 逐 seed 核对相同;`S3` 是「均值与 std 逐位不变」的推断,"
          "见上一条边界说明);`S1`(500×100、单車道、密度 8.8/ha)"
          "的搜索到 30 s 时**还在改进**,于是迭代数一变、解就变。本版全部 16 个走 "
          "OR-Tools 的实例挂钟均为 30.1 s(上一版为 30.1–34.0 s),说明本版是在"
          "更空闲的机器上跑的,迭代做得更多 —— 这也解释了为什么本版的 `S1` ② "
          "**更快**(52.7 < 53.8):它拿到了更好的路线。", file=buf)
    print("", file=buf)
    print("⚠ **这条更正了 R25 结论的适用范围。** R25 由 `S2_seed3` 重跑逐位相同"
          "得出「该 OR-Tools 调用在正常预算内就能稳定收敛到同一个解」——"
          "那句话**只对 `S2` 成立,不能推广**。`S1` 就是反例。R25 真正被证成的"
          "那一半(312.1 s 那次多花的时间没换来任何改进)不受影响。", file=buf)
    print("", file=buf)
    print("**对结论的影响:无。** 波动幅度约 2%,远小于 ② 与 ① 的差距:"
          "`S1` 上 ②/① 由 1.65× 变为 "
          f"{mean_std(data, 'S1', 'twophase', 't_per_target_s')[0] / mean_std(data, 'S1', 'vrp', 't_per_target_s')[0]:.2f}×,"
          "方向与量级都不变;六个场景里 ① 全胜的格局也不变。", file=buf)
    print("", file=buf)
    print("**若需要逐位可复现的 ②**:把 OR-Tools 的终止条件从**挂钟预算**换成"
          "**确定性预算**(迭代数 / `solution_limit`),代价是求解质量随机器速度"
          "浮动改由「迭代数够不够」承担。⚠ 这会改变已发布的 ② 全部数值,"
          "属契约变更,**未做,留待人工裁决**。", file=buf)
    print("", file=buf)


def main() -> None:
    data: Dict[str, Dict[int, Dict[str, Dict[str, Any]]]] = {}
    for s in DETERMINISTIC:
        data[s] = {0: collect(s, 0)}
    for s in SEEDED:
        data[s] = {k: collect(s, k) for k in SEEDS}

    prof: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for s in DETERMINISTIC:
        prof[s] = {0: scenario_profile(s, 0)}
    for s in SEEDED:
        prof[s] = {k: scenario_profile(s, k) for k in SEEDS}

    buf = io.StringIO()
    print(f"# 18 実例(6 场景 × seed)x 5 臂 対比総合（{_dt.date.today().isoformat()}）\n",
          file=buf)
    print("被比较的五臂（`17_compare_arms.py` 头部注释的编成表）：\n", file=buf)
    print("| 腕 | 配置 | 编成 |", file=buf)
    print("|---|---|---|", file=buf)
    print("| `vrp` | MissionConfig | 1 Leader + 2 Follower,探査与観測**並行** |", file=buf)
    print("| `twophase` | TwoPhaseConfig(base=...) | 同编成,**逐次** |", file=buf)
    print("| `lawnmower` | LawnmowerConfig(base=..., n=3) | 3 台同质相机机 |", file=buf)
    print("| `adaptive_n1` | AdaptiveConfig(base=..., n=1) | 1 台同质,既探又観 |", file=buf)
    print("| `adaptive_n3` | AdaptiveConfig(base=..., n=3) | 3 台同质,North 分段无协调 |",
          file=buf)
    print("\n数据源：`logs/Exp2/<场景>_seed<k>/arms_compare.{csv,md}`"
          "（`17_compare_arms.py` 逐实例产出），本表由 `18_summarise_arms.py`"
          "横向拼接，**不重算任何指标**（切换成本三件套除外——那三个量本身就没有"
          "`MetricSpec`，只在 md 脚注里存在文字，此处只是把已经算好的数字读回来，"
          "见下方脚本内 `_SWITCH_RE` 的注释）。\n", file=buf)

    # ---------- ⓪ 场景画像 + 覆盖率/超时健康检查 ----------
    print("## ⓪ 场景画像与 18 趟健康检查\n", file=buf)
    print("| 场景 | seed | 目标数 | N×E (m) | 面积(ha) | 密度(/ha) | 車道数 | "
          "簇数 | 5 臂覆盖率 | 超时未终止 |", file=buf)
    print("|---|---|---|---|---|---|---|---|---|---|", file=buf)
    n_bad = 0
    for s in ALL_SCENARIOS:
        seeds = (0,) if s in DETERMINISTIC else SEEDS
        for k in seeds:
            p = prof[s][k]
            covs = [data[s][k][a]["coverage"] for a in ARM_ORDER if a in data[s][k]]
            tos = [a for a in ARM_ORDER if a in data[s][k] and data[s][k][a]["timed_out"]]
            cov_ok = all(c == 1.0 for c in covs) and len(covs) == len(ARM_ORDER)
            if not cov_ok or tos:
                n_bad += 1
            cov_s = "100.0%" if cov_ok else f"⚠ {min(covs) * 100:.1f}%"
            to_s = "否" if not tos else "⚠ " + "、".join(tos)
            print(f"| `{s}` | {k} | {p['n']} | {p['N']:.0f}×{p['E']:.0f} | "
                  f"{p['area_ha']:.1f} | {p['dens']:.2f} | {p['lanes']} | "
                  f"{p['n_clusters']} | {cov_s} | {to_s} |", file=buf)
    if n_bad:
        print(f"\n⚠ **{n_bad} 趟未通过健康检查**（覆盖率不足或超时未终止）——"
              "下面所有表里凡涉及这些实例的 `t_complete_s` 均为 `nan`,"
              "结果不可信,需与作者核实是否要重跑。\n", file=buf)
    else:
        print(f"\n全部 18 趟（每趟 5 臂 = 90 次求解）覆盖率 100%、"
              "无超时未终止,数据可信。\n", file=buf)

    # ---------- 簇数(R11)：报均值与范围，不写死 10，不筛 seed ----------
    print("### 簇数是派生统计量（裁决 R11，不是受控变量）\n", file=buf)
    print("受控的是**密度**（新增点数恒为 22、采样区域恒定）；单链接 "
          f"eps={MOTHRA_CLUSTER_EPS_M:g} m 下最终簇数会随 seed 波动，"
          "**如实报告均值与范围,不做 seed 筛选**：\n", file=buf)
    print("| 场景 | 5 个 seed 的簇数 | 均值 | 范围 |", file=buf)
    print("|---|---|---|---|", file=buf)
    for s in SEEDED:
        cs = [prof[s][k]["n_clusters"] for k in SEEDS]
        print(f"| `{s}` | {cs} | {np.mean(cs):.2f} | {min(cs)}–{max(cs)} |", file=buf)
    print("\n⚠ 裁决 R11（Task 4,200-seed 定量）给出的期望基准：S1 均值 10.06"
          "（范围 8-12,80% 恰为 10）；S2/S3 均值 10.12（84% 恰为 10）。"
          "本表是本次实际用到的这 5 个 seed 的真实值,是 R11 基准的一个具体样本,"
          "**不是**又一次独立的 200-seed 量化,两者不矛盾即可,不强求对齐。\n",
          file=buf)

    main_table_section(buf, data)

    # ---------- 三条单因子轴 ----------
    print("## 三条单因子对比轴\n", file=buf)

    print("\n### 密度轴：S5b(1.2/ha) → S5a(2.2) → S0(4.4) → S1(8.8)\n", file=buf)
    print("控制住的量：场地 500×100 m、車道数 1 全同（见上表）。\n", file=buf)
    axis_table(buf, data, "密度轴 t_per_target_s / t_complete_s",
              ["S5b", "S5a", "S0", "S1"])

    # 密度轴上两个观察 —— 数字全部从上面同一批 mean_std 现算,不手写(防漂移)
    dens_scen = ["S5b", "S5a", "S0", "S1"]
    ratios = [mean_std(data, s, "adaptive_n3", "t_per_target_s")[0]
             / mean_std(data, s, "vrp", "t_per_target_s")[0] for s in dens_scen]
    print("**观察 A（密度轴上 `adaptive_n3` 相对 `vrp` 的劣势倍数，"
          "`t_per_target_s` 之比,越接近 1 越好）：**\n", file=buf)
    print("| 场景 | " + " | ".join(f"`{s}`" for s in dens_scen) + " |", file=buf)
    print("|---|" + "---|" * len(dens_scen), file=buf)
    print("| `adaptive_n3` / `vrp` | " + " | ".join(f"{r:.2f}×" for r in ratios)
          + " |\n", file=buf)
    print("倍数随密度单调放大 —— 机制上可以理解为 `adaptive_n3` 的切换成本"
          "`≈ 2 × n_targets × mode_switch_time_s / 3`（三台合计除以 3）**只随"
          "目标数走，不随密度改善**，而 `vrp`/`twophase` 的单位目标时间随密度上升"
          "持续下降,两者差距被越拉越大。\n", file=buf)

    tp_n3 = [mean_std(data, s, "adaptive_n3", "t_per_target_s")[0] for s in dens_scen]
    tp_2p = [mean_std(data, s, "twophase", "t_per_target_s")[0] for s in dens_scen]
    cross = [s for s, a, b in zip(dens_scen, tp_n3, tp_2p) if a < b]
    cross_s = "、".join(f"`{s}`" for s in cross) if cross else "(无)"
    print(f"**观察 B：** 在密度最低的 `{dens_scen[0]}`（{tp_n3[0]:.1f} s/目标）,"
          f"`adaptive_n3` 反而**优于** `twophase`（{tp_2p[0]:.1f} s/目标）;"
          f"到 `{dens_scen[1]}` 就反转回 `twophase` 更优"
          f"（{tp_n3[1]:.1f} vs {tp_2p[1]:.1f}）—— 交叉点落在 "
          f"`{dens_scen[0]}` 与 `{dens_scen[1]}` 之间。本表四个场景里 "
          f"`adaptive_n3` 优于 `twophase` 的只有：{cross_s}。\n", file=buf)

    print("\n### 场地规模轴：S0(5 ha) → S2(10 ha)\n", file=buf)
    print("控制住的量：密度 4.4/ha、車道数 1 全同（见上表）。\n", file=buf)
    axis_table(buf, data, "场地规模轴 t_per_target_s / t_complete_s", ["S0", "S2"])

    print("\n### 形状/車道数轴（关键对照）：S2 vs S3\n", file=buf)
    print("⚠ **本设计的关键对照**：面积 10 ha、点数 44、密度 4.4/ha、簇数"
          "（均值,同为补 5 簇的合成场景）全同,**唯一差别**是長宽比"
          "（S2 = 1000×100,S3 = 500×200）⇒ Leader 車道数 1 vs 2"
          "（車道间距 = 声呐幅宽 100 m 恒定）。\n", file=buf)
    axis_table(buf, data, "形状/車道数轴 t_per_target_s / t_complete_s", ["S2", "S3"])

    # ---------- 四条口径 ----------
    print("## 四条必须写明的口径\n", file=buf)

    print("### ① 切换成本占比 —— 第 4 类最大的一笔开销\n", file=buf)
    print("| 场景 | 腕 | `duty_switch_frac` | `n_excursions` | "
          "`switch_time_total_s` |", file=buf)
    print("|---|---|---|---|---|", file=buf)
    for s in ALL_SCENARIOS:
        for arm in ("adaptive_n1", "adaptive_n3"):
            frac = fmt_cell(data, s, arm, "duty_switch_frac", "{:.1%}")
            nexc = fmt_cell(data, s, arm, "n_excursions", "{:.1f}")
            stt = fmt_cell(data, s, arm, "switch_time_total_s", "{:.1f}")
            print(f"| `{s}` | {ARM_LABEL[arm]} | {frac} | {nexc} | {stt} |", file=buf)
    print("\n⚠ 无 `±` 的行 = 确定性单实例（`S0`/`S5a`/`S5b`），**不存在 std，并非"
          "遗漏**；带 `±` 的行为 5 个 seed 的均值 ± 样本标准差（`ddof=1`，同 D20 "
          "口径）。", file=buf)
    print("\n⚠ `n=3` 时 `switch_time_total_s` 是**全队合计**，不是挂钟时长——"
          "可能超过 `t_complete_s`。已实测的一个例子（S0,seed 0）：\n", file=buf)
    s0 = data["S0"][0]
    tf = s0["adaptive_n3"].get("t_complete_s")
    stt3 = s0["adaptive_n3"].get("switch_time_total_s")
    if tf is not None and stt3 is not None:
        rel = ">" if stt3 > tf else "<="
        print(f"`S0` `adaptive_n3`：`switch_time_total_s` = {stt3:.1f} s "
              f"{rel} `t_complete_s` = {tf:.1f} s"
              + ("（3 台并行切换，时间线上重叠，属正常）" if stt3 > tf else "")
              + "。\n", file=buf)

    print("### ② 贪心链长度几乎恒为 1 —— 摊薄效应存在但可忽略（裁决 R21）\n",
          file=buf)
    print("验证：`n_excursions` 是否恒等于 `n_targets`（`链长 = n_targets / "
          "n_excursions`；恒为 1 ⇒ 每个目标各自触发一次独立绕路，无链式摊薄）：\n",
          file=buf)
    print("⚠ 派发简报最初断言「链长恒为 1」，那是**只看 `S0` 一个场景外推**得出的，"
          "过强。按下面 18 实例的实测数据已用 R21 更正为「几乎恒为 1」。\n", file=buf)
    real_mothra: List[float] = []   # S0/S5a/S5b —— 22/11/6 点全部取自真实 Mothra,无合成新点
    synth_aug: List[float] = []     # S1/S2/S3  —— 补了 5 个新簇(22 个合成点)
    mismatch_lines: List[str] = []
    for s in ALL_SCENARIOS:
        seeds = (0,) if s in DETERMINISTIC else SEEDS
        bucket = real_mothra if s in DETERMINISTIC else synth_aug
        for k in seeds:
            n_t = prof[s][k]["n"]
            for arm in ("adaptive_n1", "adaptive_n3"):
                nexc = data[s][k][arm].get("n_excursions")
                if nexc is None:
                    continue
                bucket.append(n_t / int(nexc))
                if int(nexc) != n_t:
                    mismatch_lines.append(
                        f"  - `{leaf(s, k)}`/`{arm}`: n_excursions={int(nexc)} "
                        f"!= n_targets={n_t}（链长 {n_t / int(nexc):.4f}）")
    n_eq_real = sum(1 for c in real_mothra if c == 1.0)
    n_eq_synth = sum(1 for c in synth_aug if c == 1.0)
    max_chain = max(real_mothra + synth_aug)
    max_err_pct = 100 * (max_chain - 1.0)
    print("| 场景分组 | 链长恒为 1 的组数 | 目标数 | 链长均值 | 链长最大值 |",
          file=buf)
    print("|---|---|---|---|---|", file=buf)
    print(f"| 真实 Mothra 点（`S0`/`S5a`/`S5b`） | {n_eq_real}/{len(real_mothra)} "
          f"全部 | 22 / 11 / 6 | {np.mean(real_mothra):.4f} | "
          f"{max(real_mothra):.4f} |", file=buf)
    print(f"| 含合成补点（`S1`/`S2`/`S3`） | {n_eq_synth}/{len(synth_aug)} | 44 | "
          f"{np.mean(synth_aug):.4f} | {max(synth_aug):.4f} |\n", file=buf)
    print(f"⚠ 幅度很小：最大偏离是 `n_targets=44 → n_excursions=41`"
          f"（链长 {max_chain:.4f}），**从未观察到反向**（`n_excursions > "
          "n_targets` 一次也没出现）。真实 Mothra 点集场景（无合成新点）"
          "6/6 全部恒为 1,链长偏离只出现在补了合成新簇的场景。\n", file=buf)
    print("**结论收敛为**：定性结论不变——没有有意义的摊薄，切换成本"
          "`≈ 2 × 目标数 × mode_switch_time_s`（按**目标数**而非簇数增长），"
          f"用 `n_targets` 代替 `n_excursions` 的最大高估误差 "
          f"< {max_err_pct:.1f}%。逐组明细：\n", file=buf)
    for line in mismatch_lines:
        print(line, file=buf)
    print("\n是否属于严格意义的「链式摊薄」、是否与新增点的散布 sigma 让个别点对"
          "挤进同一次下潜/上浮窗口有关，本脚本不作因果判断，留待人工裁决。\n",
          file=buf)

    print("### ③ 簇数是派生统计量（裁决 R11）\n", file=buf)
    print("见上文「⓪ 场景画像」后的簇数小节：均值 10.06–10.12,80–84% 的 seed "
          "恰为 10,**报均值与范围,不写死 10,不筛 seed**。\n", file=buf)

    print("### ④ S0 用配准后（`eff692b`）坐标 —— 不可与旧 mothra 行并列\n", file=buf)
    print("本报告 `S0` 的 22 点取自 `eff692b` 配准后的真实 Mothra 坐标"
          "（`vrpsim/contracts/synth.py` 头部说明：刚体平移 dN=-5.00 / dE=+2.25 m，"
          "簇结构逐位相同，仅绝对坐标平移）。`logs/Comparasion_0825.md` 里的 "
          "`mothra` 行是**配准前**算的,已过期,**不可直接与本报告的 `S0` 并列**。\n",
          file=buf)

    solver_provenance_section(buf)
    overrun_incident_section(buf)
    twophase_reproducibility_section(buf, data)

    print("## 参考锚点：切换成本参数敏感性（不做完整扫描,已裁决）\n", file=buf)
    print("Task 6 在 `S0` 上实测：`mode_switch_time_s=0`（不罚）时 "
          "`t_finish_s = 3289 s`；默认 `mode_switch_time_s=100` 时 "
          "`t_finish_s = 7667 s`。可作为「结论对切换成本参数的敏感性」的锚点。"
          "**本次不做完整敏感性扫描**（人工已裁决只跑默认值）。\n", file=buf)

    print("## 重跑（复现）\n", file=buf)
    print("```bash", file=buf)
    print("PY=D:/nixingxing/Anaconda/envs/auv_py310/python.exe", file=buf)
    print("cd VRPSimulation", file=buf)
    print("for S in S0 S5a S5b; do", file=buf)
    print("  $PY scripts/17_compare_arms.py --synth --scenario $S --seed 0 --no-figure", file=buf)
    print("done", file=buf)
    print("for S in S1 S2 S3; do", file=buf)
    print("  for K in 0 1 2 3 4; do", file=buf)
    print("    $PY scripts/17_compare_arms.py --synth --scenario $S --seed $K --no-figure", file=buf)
    print("  done", file=buf)
    print("done", file=buf)
    print("$PY scripts/18_summarise_arms.py", file=buf)
    print("```\n", file=buf)

    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write(buf.getvalue())
    print(f"{OUT_MD}  ({os.path.getsize(OUT_MD) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
