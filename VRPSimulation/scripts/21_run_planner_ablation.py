#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""21 — 実験3 规划器消融批跑(D28)。

{vrp, twophase} × {exact, greedy, nearest, random(种子 0-4)} × 18 实例 = 288 次。
其余配置沿用 17_compare_arms.py(MissionConfig(max_mission_time_s=40000))。
③ lawnmower / ④ adaptive 不在此跑 —— 22 直接读 logs/Exp2/ 的实验2 结果。

硬性验收(spec §6.1):vrp_exact 与 tests/fixtures/exp3_exact_fingerprints.json 逐位一致,
任一不一致 ⇒ 写 logs/ablation/exact_invariance.md 并以退出码 1 结束。

运行:
  D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/21_run_planner_ablation.py
  D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/21_run_planner_ablation.py --only S5b_seed0
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import os
import sys
from dataclasses import asdict, replace
from typing import Any, Dict, List

from vrpsim import ablation  # noqa: E402
from vrpsim.contracts.config import DEFAULT_DATA_DIR  # noqa: E402
from vrpsim.contracts.metrics import SCENARIO_TWOPHASE, SCENARIO_VRP  # noqa: E402
from vrpsim.contracts.mission import MissionConfig  # noqa: E402
from vrpsim.contracts.twophase import TwoPhaseConfig  # noqa: E402
from vrpsim.mission import run_mission, save_result  # noqa: E402
from vrpsim.report import write_metric_csv  # noqa: E402
from vrpsim.twophase import run_twophase, save_twophase_result  # noqa: E402

LOGS_DIR = os.path.join(os.path.dirname(DEFAULT_DATA_DIR), "logs")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-time", type=float, default=40000.0)
    ap.add_argument("--only", nargs="*", default=None, help="只跑这些 leaf")
    ap.add_argument("--dwell", type=float, default=None, help="観測停留 τd [s];缺省 = MissionConfig 默认")
    ap.add_argument("--no-proj-dwell", action="store_true", help="dwell_at_projection=False")
    ap.add_argument("--logs-dir", default=None, help="缺省 logs/ablation")
    ap.add_argument("--data-dir", default=None, help="缺省 data/ablation")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    # 非默认配置时 exact 指纹(实验3 原始口径)本就不该一致 ⇒ 不做硬性验收
    nondefault = args.dwell is not None or args.no_proj_dwell
    abl_logs = args.logs_dir or os.path.join(LOGS_DIR, "ablation")
    abl_data = args.data_dir or os.path.join(DEFAULT_DATA_DIR, "ablation")
    with open(ablation.FINGERPRINT_FIXTURE, encoding="utf-8") as f:
        fixture = json.load(f)
    inv: List[str] = []
    bad = 0
    for spec_id, seed, leaf in ablation.INSTANCES:
        if args.only and leaf not in args.only:
            continue
        mw = ablation.load_instance_world(spec_id, seed)
        data_dir = os.path.join(abl_data, leaf)
        cfgs: Dict[str, Any] = {}
        rows: List[Dict[str, Any]] = []
        for arch, planner, pseed in ablation.run_grid():
            rid = ablation.run_id(arch, planner, pseed)
            base = MissionConfig(max_mission_time_s=args.max_time, solver=planner,
                                 planner_seed=pseed)
            if args.dwell is not None:
                base = replace(base, dwell_time_s=float(args.dwell))
            if args.no_proj_dwell:
                base = replace(base, dwell_at_projection=False)
            _d = asdict(base); _d.pop("sim", None)
            cfgs[rid] = _d
            p = os.path.join(data_dir, f"{rid}.npz")
            if arch == "vrp":
                res = run_mission(base, mw)
                save_result(res, p)
                scen = SCENARIO_VRP
            else:
                res = run_twophase(TwoPhaseConfig(base=base), mw)
                save_twophase_result(res, p)
                scen = SCENARIO_TWOPHASE
            s = res.summary()
            rows.append({"run_id": rid, "arch": arch, "planner": planner,
                         "planner_seed": pseed, "scenario": scen, "metrics": s})
            print(f"{leaf:10s} {rid:22s} 観測 {s['visited']}/{s['n_targets']} "
                  f"t/目标 {s['t_per_target_s']:.2f}s  timed_out={s.get('timed_out')}")
            if arch == "vrp" and planner == "exact" and not nondefault:
                diff = ablation.compare_fingerprints(fixture[leaf],
                                                     ablation.mission_fingerprint(p))
                inv.append(f"| `{leaf}` | {'✓ 逐位一致' if not diff else '✗ ' + ', '.join(diff)} |")
                bad += bool(diff)
        leaf_logs_dir = os.path.join(abl_logs, leaf)
        os.makedirs(leaf_logs_dir, exist_ok=True)  # write_metric_csv 不建目录(与 save_result 不同)
        with open(os.path.join(leaf_logs_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfgs, f, ensure_ascii=False, indent=2, default=str)
        write_metric_csv(rows, os.path.join(leaf_logs_dir, "ablation.csv"),
                         lead_cols=("run_id", "arch", "planner", "planner_seed", "scenario"),
                         scenarios=(SCENARIO_VRP, SCENARIO_TWOPHASE))
    # --only 只跑部分实例时不能覆盖全量的 exact_invariance.md(否则未跑到的实例会从报告里消失,
    # 误读为"缺失=有问题");改写到 _partial 文件,全量报告保持只由完整批跑产生。
    fname = "exact_invariance_partial.md" if args.only else "exact_invariance.md"
    if nondefault:
        print("\n非默认配置(--dwell / --no-proj-dwell):跳过 exact 指纹验收")
        return 0
    out = os.path.join(abl_logs, fname)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# ① exact 逐位不变性(spec §6.1,硬性)\n\n| 实例 | 结果 |\n|---|---|\n")
        f.write("\n".join(inv) + "\n")
    print(f"\nexact 不变性:{len(inv) - bad}/{len(inv)} 一致 → {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
