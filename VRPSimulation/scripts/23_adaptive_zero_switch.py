#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""23 — 实验2 补跑:同质自適応基线的切换成本对照(0 s / 44 s,对照默认 100 s)。

实验2(`17_compare_arms.py`)按人工裁决只跑了 `mode_switch_time_s=100` 的默认值。
spec 2026-09-10 §4.3 / §4.5 已给出推导区间 44–110 s,并注明 0 s 是合法的「不罚」对照,
可直接补跑、无需重新设计。本脚本只跑 adaptive_n1 / adaptive_n3 两个腕,
其余三腕(vrp / twophase / lawnmower)与切换成本无关,直接读实验2 的既有落盘。

每个实例做两件事:
  1. **复现检查**:用 mode_switch_time_s=100 重跑,与实验2 的 arms_compare.csv
     逐项比对。对不上 ⇒ 当前代码已偏离实验2,补跑结果不能和实验2 并列,立即报错。
  2. **对照组**:按 --mst 给出的每个切换时间重跑,落盘。

除 mode_switch_time_s 外,配置与实验2 完全相同:
  base = MissionConfig(max_mission_time_s=40000)(同 17 的默认 --max-time)

输入 : data/scenarios/synth/<id>/world.npz          (16 生成的合成场景)
       logs/Exp2/<inst>/arms_compare.csv              (实验2 结果,复现检查与对比基准)
输出 : data/arms_switch_cost/<inst>/adaptive_n{1,3}_mst{0,44}.npz
       logs/Exp2_switch_cost/adaptive_switch_cost_runs.csv     一行 = 实例 x 腕 x 切换时间
       logs/Exp2_switch_cost/adaptive_switch_cost_summary.md   按场景聚合的对比表 + 口径说明

运行: D:/nixingxing/Anaconda/envs/auv_py310/python.exe VRPSimulation/scripts/23_adaptive_zero_switch.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
import math
import os
import re
import sys
from dataclasses import asdict, replace
from typing import Any, Dict, List

import numpy as np

from vrpsim.adaptive import run_adaptive, save_adaptive_result  # noqa: E402
from vrpsim.contracts.adaptive import AdaptiveConfig  # noqa: E402
from vrpsim.contracts.config import DEFAULT_DATA_DIR  # noqa: E402
from vrpsim.contracts.mission import MissionConfig  # noqa: E402
from vrpsim.synth import synth_scenario_dir  # noqa: E402
from vrpsim.world import load_world  # noqa: E402

LOGS_DIR = os.path.join(os.path.dirname(DEFAULT_DATA_DIR), "logs")
SCENARIO_ORDER = ["S5b", "S5a", "S0", "S1", "S2", "S3"]
REF_MST = 100.0          # 实验2 的默认值,用于复现检查
KEYS = ["t_finish_s", "t_complete_s", "t_per_target_s", "coverage", "visited",
        "n_targets", "fleet_distance_m", "duty_switch_frac", "n_excursions",
        "switch_time_total_s"]
CHECK_KEYS = ["t_finish_s", "t_per_target_s", "fleet_distance_m"]

# spec §4.3 的推导量(写进报告,不参与仿真)
SONAR_ALT_M = 25.0       # 声呐探査高度(人工输入 20–30 m 取中值)
CAMERA_ALT_M = 3.0       # 相机観測高度(footprint_lateral_m=6.0 + HFOV 90° 反推)
VZ_RANGE_MPS = (0.2, 0.5)


def parse_inst(name: str):
    m = re.fullmatch(r"(S\w+?)_seed(\d+)", name)
    return (m[1], int(m[2])) if m else None


def read_arms_csv(path: str) -> Dict[str, Dict[str, str]]:
    with open(path, encoding="utf-8-sig") as f:
        return {r["run_id"]: r for r in csv.DictReader(f)}


def fnum(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp2-dir", default=os.path.join(LOGS_DIR, "Exp2"))
    ap.add_argument("--out-logs", default=os.path.join(LOGS_DIR, "Exp2_switch_cost"))
    ap.add_argument("--out-data", default=os.path.join(DEFAULT_DATA_DIR, "arms_switch_cost"))
    ap.add_argument("--mst", default="0,44", help="补跑的切换时间 [s],逗号分隔")
    ap.add_argument("--max-time", type=float, default=40000.0, help="同 17 的默认值")
    ap.add_argument("--only", nargs="*", default=None, help="只跑这些实例(调试用)")
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--dwell", type=float, default=None,
                    help="覆盖 MissionConfig.dwell_time_s(同 17 的 --dwell;默认不改)")
    ap.add_argument("--no-proj-dwell", action="store_true",
                    help="dwell_at_projection=False(同 17 的 --no-proj-dwell)")
    args = ap.parse_args()
    msts = [float(x) for x in args.mst.split(",") if x.strip()]

    insts = sorted(d for d in os.listdir(args.exp2_dir)
                   if parse_inst(d) and os.path.isfile(
                       os.path.join(args.exp2_dir, d, "arms_compare.csv")))
    if args.only:
        insts = [i for i in insts if i in args.only]
    print(f"实例 {len(insts)} 个;补跑切换时间 {msts} s(另跑 {REF_MST:g} s 做复现检查)")
    os.makedirs(args.out_logs, exist_ok=True)

    base = MissionConfig(max_mission_time_s=args.max_time)
    if args.dwell is not None:
        base = replace(base, dwell_time_s=float(args.dwell))
    if args.no_proj_dwell:
        base = replace(base, dwell_at_projection=False)
    rows: List[Dict[str, Any]] = []
    cfg_log: Dict[str, Any] = {"command": " ".join(sys.argv), "runs": {}}
    mismatches: List[str] = []

    for inst in insts:
        scen, seed = parse_inst(inst)
        mw = load_world(os.path.join(synth_scenario_dir(scen, seed), "world.npz"))
        ref = read_arms_csv(os.path.join(args.exp2_dir, inst, "arms_compare.csv"))
        for n in (1, 3):
            for mst in [REF_MST] + msts:
                cfg = AdaptiveConfig(base=base, n_vehicles=n, mode_switch_time_s=mst)
                res = run_adaptive(cfg, mw)
                s = res.summary()
                c = asdict(cfg)
                c["base"].pop("sim", None)
                cfg_log["runs"][f"{inst}/adaptive_n{n}_mst{mst:g}"] = c
                row = {"instance": inst, "scenario": scen, "seed": seed,
                       "arm": f"adaptive_n{n}", "mode_switch_time_s": mst,
                       "timed_out": bool(s.get("timed_out", False))}
                row.update({k: s.get(k, math.nan) for k in KEYS})
                rows.append(row)
                tag = f"{inst}/adaptive_n{n}/mst={mst:g}"
                print(f"  {tag:34s} 観測 {s['visited']}/{s['n_targets']}  "
                      f"t_finish {s['t_finish_s']:.1f}s  t/目标 {s['t_per_target_s']:.1f}s")
                if mst == REF_MST:
                    r = ref.get(f"adaptive_n{n}")
                    for k in CHECK_KEYS:
                        a, b = float(s[k]), fnum(r[k]) if r else math.nan
                        if not np.isclose(a, b, rtol=args.rtol, atol=1e-6):
                            mismatches.append(f"{tag}: {k} 现={a} 实验2={b}")
                else:
                    d = os.path.join(args.out_data, inst)
                    os.makedirs(d, exist_ok=True)
                    save_adaptive_result(res, os.path.join(d, f"adaptive_n{n}_mst{mst:g}.npz"))

    out_csv = os.path.join(args.out_logs, "adaptive_switch_cost_runs.csv")
    cols = ["instance", "scenario", "seed", "arm", "mode_switch_time_s", "timed_out"] + KEYS
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\n明细 → {out_csv}")
    with open(os.path.join(args.out_logs, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_log, f, ensure_ascii=False, indent=2, default=str)

    if mismatches:
        print("\n✗ 复现检查失败 —— 当前代码与实验2 落盘不一致,补跑结果不可与实验2 并列:")
        for m in mismatches:
            print("   ", m)
        sys.exit(1)
    print(f"✓ 复现检查通过:mode_switch_time_s={REF_MST:g} 的 adaptive_n1/n3 与实验2 逐项一致")

    write_summary(rows, insts, msts, args)


def _ms(vals: List[float], fmt: str = "{:.1f}") -> str:
    v = [x for x in vals if not math.isnan(x)]
    if not v:
        return "—"
    if len(v) == 1 or np.allclose(v, v[0]):
        return fmt.format(v[0])
    return f"{fmt.format(np.mean(v))} ± {fmt.format(np.std(v, ddof=1))}"


def physics_note() -> List[str]:
    dh = SONAR_ALT_M - CAMERA_ALT_M
    lo, hi = dh / VZ_RANGE_MPS[1], dh / VZ_RANGE_MPS[0]
    return [
        "## 为什么 44 s 是切换成本的物理下限\n",
        "同质自適応 AUV 每観測一次目标,要从声呐探査高度下潜到相机観測高度,観測完再上浮回去"
        "(spec 2026-09-10 §4.3)。一次切换的耗时至少等于走完这段高度差所需的时间:\n",
        "| 量 | 取值 | 来源 |",
        "|---|---|---|",
        f"| 声呐探査高度 | {SONAR_ALT_M:g} m | 人工输入(20–30 m)取中值 |",
        f"| 相机観測高度 | {CAMERA_ALT_M:g} m | 已冻结的相机横向足迹 6.0 m + HFOV 90° 反推:"
        f"h = (6.0/2) / tan(45°) = 3 m |",
        f"| 单程高度差 Δh | **{dh:g} m** | {SONAR_ALT_M:g} − {CAMERA_ALT_M:g} |",
        f"| 升降速率 v_z | {VZ_RANGE_MPS[0]:g}–{VZ_RANGE_MPS[1]:g} m/s | 人工输入(典型值假设) |",
        f"| 单次切换耗时 Δh / v_z | **{lo:g} s**(v_z={VZ_RANGE_MPS[1]:g})– {hi:g} s"
        f"(v_z={VZ_RANGE_MPS[0]:g}) | 导出 |",
        "",
        f"取 v_z 的上限 {VZ_RANGE_MPS[1]:g} m/s 得到的 **{lo:g} s 是下限**,理由有两层:\n",
        f"1. **它只算了纯垂直位移。** {lo:g} s 假设 AUV 从一开始就以最大升降速率匀速走完 {dh:g} m,"
        "到位立即可用。实际切换还要加上:加速/减速段、接近目标高度时的定高收敛(防止过冲触底)、"
        "俯仰姿态调整,以及声呐与相机的模式切换和数据稳定时间。这些只会让时间变长,不会变短。",
        f"2. **{VZ_RANGE_MPS[1]:g} m/s 已是升降速率区间的上端。** 再快就超出人工给定的典型值区间;"
        "在近底 3 m 的观测高度附近,出于避碰,实际下潜通常还会主动减速。\n",
        "因此在本研究冻结的高度设定下(声呐 25 m / 相机 3 m),任何真实的同质 AUV 单次切换都不会"
        f"短于 {lo:g} s。{lo:g} s 是对自適応基线**最有利**的物理可达设定;0 s 则是物理上不可达的"
        "理论极限,只用来回答「完全不计切换成本时结论是否成立」。\n",
        "⚠ 口径:这个下限是**以冻结的高度设定为前提**的。声呐高度取区间下端 20 m 时,"
        f"Δh = 17 m,同样算法得到 {17/VZ_RANGE_MPS[1]:g} s。论文里应写成"
        f"「在声呐 25 m / 相机 3 m 的设定下,切换耗时的物理下限为 {lo:g} s」,"
        "不要写成与高度设定无关的绝对下限。升降速率与高度均为典型值假设,非本仓库实测量(spec §4.5)。\n",
    ]


def write_summary(rows, insts, msts, args) -> None:
    ref = {i: read_arms_csv(os.path.join(args.exp2_dir, i, "arms_compare.csv")) for i in insts}
    all_mst = [REF_MST] + msts

    def adap(inst_or_scen, arm, mst, key="t_per_target_s", by="scenario"):
        return [float(r[key]) for r in rows if r[by] == inst_or_scen and r["arm"] == arm
                and r["mode_switch_time_s"] == mst]

    def other(scen, arm, key="t_per_target_s"):
        return [fnum(ref[i][arm][key]) for i in insts if parse_inst(i)[0] == scen]

    scens = [s for s in SCENARIO_ORDER if any(parse_inst(i)[0] == s for i in insts)]
    L: List[str] = []
    w = L.append
    w("# 实验2 补跑:同质自適応基线 切换成本对照\n")
    extra = ""
    if args.dwell is not None:
        extra += f", dwell_time_s={args.dwell:g}"
    if args.no_proj_dwell:
        extra += ", dwell_at_projection=False"
    w("由 `scripts/23_adaptive_zero_switch.py` 生成。除 `mode_switch_time_s` 外配置与实验2 完全相同"
      f"(`MissionConfig(max_mission_time_s={args.max_time:g}{extra})`,USBL 15 s / 单跳 2 s 等均为默认;"
      "逐趟完整配置见同目录 `config.json`)。"
      f"vrp / twophase / lawnmower 三列直接读实验2 落盘(`{os.path.relpath(args.exp2_dir, os.path.dirname(LOGS_DIR))}"
      "/<inst>/arms_compare.csv`),未重跑。\n")
    w(f"切换时间三档:**{REF_MST:g} s**(实验2 默认,保守端)、**44 s**(物理下限,见下节)、"
      "**0 s**(物理不可达的理论极限)。\n")
    w(f"✓ 复现检查:`mode_switch_time_s={REF_MST:g}` 重跑的 adaptive_n1/n3 与实验2 在 "
      f"{', '.join(CHECK_KEYS)} 上逐项一致 ⇒ 当前代码可复现实验2,补跑结果可与之并列。\n")
    n_to = sum(r["timed_out"] for r in rows)
    cov_bad = [r for r in rows if fnum(r["coverage"]) < 1.0]
    w(f"健康检查:{len(rows)} 趟中超时 {n_to} 趟,覆盖率 <100% 的 {len(cov_bad)} 趟。"
      "S1/S2/S3 为 5 个 seed 的均值 ± 样本标准差(ddof=1),其余场景单 seed。\n")

    L.extend(physics_note())

    for key, title in (("t_per_target_s", "単位目標あたり所要時間 t_per_target_s [s/目標] ↓"),
                       ("t_finish_s", "任务完成时刻 t_finish_s [s] ↓")):
        w(f"\n## {title}\n")
        hdr = "| 场景 | 局部VRP(提案) | 二段式 | lawnmower |"
        for n in (1, 3):
            for m in all_mst:
                hdr += f" 自適応 n={n} ({m:g} s) |"
        w(hdr)
        w("|---" * (4 + 2 * len(all_mst)) + "|")
        for sc in scens:
            line = (f"| `{sc}` | {_ms(other(sc,'vrp',key))} | {_ms(other(sc,'twophase',key))} "
                    f"| {_ms(other(sc,'lawnmower',key))} |")
            for n in (1, 3):
                for m in all_mst:
                    line += f" {_ms(adap(sc, f'adaptive_n{n}', m, key))} |"
            w(line)

    w("\n## 相对位置:自適応 / 对照方法 的 t_per_target_s 比值(按实例配对后取均值)\n")
    w("比值 > 1 表示该自適応配置**慢于**分母方法。\n")
    hdr = "| 场景 |"
    combos = [(n, m, d) for d in ("vrp", "twophase") for n in (1, 3) for m in all_mst]
    for n, m, d in combos:
        hdr += f" n={n}({m:g}s)/{d} |"
    w(hdr)
    w("|---" * (1 + len(combos)) + "|")
    for sc in scens:
        si = [i for i in insts if parse_inst(i)[0] == sc]
        line = f"| `{sc}` |"
        for n, m, d in combos:
            rs = [adap(i, f"adaptive_n{n}", m, by="instance")[0] / fnum(ref[i][d]["t_per_target_s"])
                  for i in si]
            line += f" {_ms(rs, '{:.2f}')}× |"
        w(line)

    out_md = os.path.join(args.out_logs, "adaptive_switch_cost_summary.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"汇总 → {out_md}")


if __name__ == "__main__":
    main()
