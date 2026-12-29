#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""24 — 重跑 ROCS-U(局部VRP,vrp 臂),仅改 `dwell_at_projection=False`。

范围
================================================================================
  实验2(Exp B)的 vrp 臂     ⇐ 与实验3 的 vrp_exact 是同一份配置(实验3 已验证逐位相同),
                                 故只跑一次 exact,同时用作两处。
  实验3(Exp C)的 vrp 臂     {exact, greedy, nearest, random s0-s4} × 18 实例 = 144 次。

不重跑的臂(与 dwell_at_projection 无关,直接复制原结果):
  twophase  —— 序列里没有投影点(contracts/twophase.py:150),该开关无从生效;
  lawnmower —— 用自己的 `dwell_at_turn` 覆盖该字段(contracts/lawnmower.py:145);
  adaptive  —— 不经过 Follower 队列,不读该字段。

除 dwell_at_projection 外,配置与原实验完全相同:
  MissionConfig(max_mission_time_s=40000, solver=<planner>, planner_seed=<seed>)

复现前置检查(默认开):先以 dwell_at_projection=True 跑 vrp exact,与
tests/fixtures/exp3_exact_fingerprints.json 逐位比对。任一不一致 ⇒ 当前代码已偏离
原实验,重跑结果不能与原实验并列,立即退出(码 1)。

输出(按现有 Exp2 / Exp3 的目录格式,汇总脚本可直接读):
  logs/Rerun_noProjDwell/
      README.md                                    本次重跑的口径说明
      Exp2/<leaf>/arms_compare.csv                 vrp 行为重跑值,其余四臂原样复制
      Exp2/<leaf>/arms_compare.md                  原样复制 + 顶部提示(表内 vrp 为旧值,以 csv 为准)
      Exp2/arms_summary.md                         18_summarise_arms.py 产出
      ablation/<leaf>/ablation.csv                 vrp_* 行为重跑值,twophase_* 行原样复制
      planner_ablation_summary.md                  22_summarise_planner_ablation.py 产出
  data/rerun_noProjDwell/
      ablation/<leaf>/vrp_<planner>[_s<k>].{npz,_assignments.json,_timeline.csv}
      arms/<leaf>/mission.*                        = vrp_exact 的副本(18 读它出求解器口径)
      arms/<leaf>/twophase.npz                     原样复制(18 读它出二段式分工)

运行:
  D:/nixingxing/Anaconda/envs/auv_py310/python.exe VRPSimulation/scripts/24_rerun_rocsu_no_proj_dwell.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import importlib.util
import json
import os
import shutil
import sys
import time
from dataclasses import replace
from typing import Any, Dict, List

from vrpsim import ablation  # noqa: E402
from vrpsim.contracts.config import DEFAULT_DATA_DIR  # noqa: E402
from vrpsim.contracts.mission import MissionConfig  # noqa: E402
from vrpsim.mission import run_mission, save_result  # noqa: E402

SIM_ROOT = os.path.dirname(DEFAULT_DATA_DIR)
LOGS_DIR = os.path.join(SIM_ROOT, "logs")
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
TAG = "noProjDwell"
LEAD_COLS = ("run_id", "arch", "planner", "planner_seed", "scenario")


# ----------------------------------------------------------------------
def flat_summary(s: Dict[str, Any]) -> Dict[str, str]:
    """summary() → CSV 单元格。向量指标展开为 key_i,None → 空格(同 write_metric_csv)。"""
    out: Dict[str, str] = {}
    for k, v in s.items():
        if isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                out[f"{k}_{i}"] = "" if x is None else str(x)
        else:
            out[k] = "" if v is None else str(v)
    return out


def rewrite_csv(src: str, dst: str, new_rows: Dict[str, Dict[str, Any]]) -> None:
    """按原表头重写:run_id 在 new_rows 里的行换成新指标,其余行原样保留。"""
    with open(src, encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        header = list(rd.fieldnames or [])
        rows = list(rd)
    seen = set()
    for r in rows:
        rid = r["run_id"]
        if rid in new_rows:
            flat = flat_summary(new_rows[rid])
            for c in header:
                if c in LEAD_COLS:
                    continue                      # 标识列保持原样
                r[c] = flat.get(c, "")            # 新值;summary 里没有的列置空(同 write_metric_csv)
            seen.add(rid)
    missing = set(new_rows) - seen
    if missing:
        raise RuntimeError(f"{src} 里找不到要替换的行: {sorted(missing)}")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""),
                                                  os.path.join(SCRIPTS_DIR, name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MD_BANNER = ("> ⚠ **重跑说明(dwell_at_projection=False)**:本文件为原实验2 报告的原样副本,"
             "**表内 vrp(局部VRP / ROCS-U)一行仍是旧值**。重跑后的 vrp 数值以同目录 "
             "`arms_compare.csv` 为准;其余四臂未重跑,数值不变。本文件仅供 18 读取切换成本脚注。\n\n")


# ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-time", type=float, default=40000.0)
    ap.add_argument("--only", nargs="*", default=None, help="只跑这些 leaf(调试用)")
    ap.add_argument("--exp2-dir", default=os.path.join(LOGS_DIR, "Exp2"))
    ap.add_argument("--exp3-dir", default=os.path.join(LOGS_DIR, "ablation"))
    ap.add_argument("--out-logs", default=os.path.join(LOGS_DIR, f"Rerun_{TAG}"))
    ap.add_argument("--out-data", default=os.path.join(DEFAULT_DATA_DIR, f"rerun_{TAG}"))
    ap.add_argument("--skip-repro-check", action="store_true")
    args = ap.parse_args()

    with open(ablation.FINGERPRINT_FIXTURE, encoding="utf-8") as f:
        fixture = json.load(f)

    grid = [(a, p, s) for a, p, s in ablation.run_grid() if a == "vrp"]
    insts = [x for x in ablation.INSTANCES if not args.only or x[2] in args.only]
    print(f"实例 {len(insts)} 个 × vrp {len(grid)} 种规划器配置 = {len(insts) * len(grid)} 次重跑")

    repro_bad: List[str] = []
    t0 = time.time()
    for spec_id, seed, leaf in insts:
        mw = ablation.load_instance_world(spec_id, seed)

        # ---- 复现前置检查:原配置(dwell_at_projection=True)vrp exact 必须逐位一致 ----
        if not args.skip_repro_check:
            tmp = os.path.join(args.out_data, "_repro_check", leaf, "vrp_exact.npz")
            base0 = MissionConfig(max_mission_time_s=args.max_time, solver="exact",
                                  planner_seed=0)
            assert base0.dwell_at_projection is True
            save_result(run_mission(base0, mw), tmp)
            diff = ablation.compare_fingerprints(fixture[leaf], ablation.mission_fingerprint(tmp))
            if diff:
                repro_bad.append(f"{leaf}: {', '.join(diff)}")
                print(f"  ✗ {leaf} 复现失败: {diff}")
                continue

        # ---- 重跑 vrp 臂 ----
        new: Dict[str, Dict[str, Any]] = {}
        data_dir = os.path.join(args.out_data, "ablation", leaf)
        for arch, planner, pseed in grid:
            rid = ablation.run_id(arch, planner, pseed)
            cfg = replace(MissionConfig(max_mission_time_s=args.max_time, solver=planner,
                                        planner_seed=pseed), dwell_at_projection=False)
            res = run_mission(cfg, mw)
            save_result(res, os.path.join(data_dir, f"{rid}.npz"))
            s = res.summary()
            new[rid] = s
            print(f"  {leaf:10s} {rid:18s} 観測 {s['visited']}/{s['n_targets']} "
                  f"t/目标 {s['t_per_target_s']:.2f}s  timed_out={s.get('timed_out')}")

        # ---- Exp3 格式:ablation.csv(vrp_* 换新,twophase_* 原样)----
        rewrite_csv(os.path.join(args.exp3_dir, leaf, "ablation.csv"),
                    os.path.join(args.out_logs, "ablation", leaf, "ablation.csv"), new)

        # ---- Exp2 格式:arms_compare.csv(vrp 行换成 vrp_exact)+ md 副本 ----
        e2_src = os.path.join(args.exp2_dir, leaf)
        e2_dst = os.path.join(args.out_logs, "Exp2", leaf)
        rewrite_csv(os.path.join(e2_src, "arms_compare.csv"),
                    os.path.join(e2_dst, "arms_compare.csv"), {"vrp": new["vrp_exact"]})
        with open(os.path.join(e2_src, "arms_compare.md"), encoding="utf-8") as f:
            md = f.read()
        with open(os.path.join(e2_dst, "arms_compare.md"), "w", encoding="utf-8") as f:
            f.write(MD_BANNER + md)

        # ---- 18 需要的 npz:mission.* = vrp_exact 副本,twophase.npz 原样 ----
        arms_dst = os.path.join(args.out_data, "arms", leaf)
        os.makedirs(arms_dst, exist_ok=True)
        for suf in (".npz", "_assignments.json", "_timeline.csv"):
            src = os.path.join(data_dir, f"vrp_exact{suf}")
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(arms_dst, f"mission{suf}"))
        shutil.copy2(os.path.join(DEFAULT_DATA_DIR, "arms", leaf, "twophase.npz"),
                     os.path.join(arms_dst, "twophase.npz"))

    shutil.rmtree(os.path.join(args.out_data, "_repro_check"), ignore_errors=True)
    print(f"\n批跑耗时 {time.time() - t0:.0f} s")
    if repro_bad:
        print("\n✗ 复现前置检查失败 —— 当前代码与原实验不一致,重跑结果不可并列:")
        for m in repro_bad:
            print("   ", m)
        return 1
    if args.only:
        print("(--only:跳过汇总)")
        return 0

    summarise(args)
    write_readme(args)
    return 0


def summarise(args) -> None:
    """用现有 18 / 22 出汇总,只把它们的读写根目录指到重跑文件夹。"""
    m18 = load_script("18_summarise_arms.py")
    m18.ARMS_DIR = os.path.join(args.out_logs, "Exp2")
    m18.OUT_MD = os.path.join(args.out_logs, "Exp2", "arms_summary.md")
    m18.DEFAULT_DATA_DIR = args.out_data
    argv = sys.argv
    sys.argv = [argv[0]]
    try:
        m18.main()
        m22 = load_script("22_summarise_planner_ablation.py")
        m22.LOGS_DIR = args.out_logs
        m22.main()
    finally:
        sys.argv = argv
    print(f"汇总 → {m18.OUT_MD}")
    print(f"汇总 → {os.path.join(args.out_logs, 'planner_ablation_summary.md')}")


def write_readme(args) -> None:
    txt = f"""# 重跑:ROCS-U(vrp 臂)`dwell_at_projection=False`

由 `scripts/24_rerun_rocsu_no_proj_dwell.py` 生成。

## 改了什么
只改一个字段:`MissionConfig.dwell_at_projection` 由默认 `True` 改为 **`False`**
—— Follower 到达序列末尾的投影点(窗口前边界上的追赶点)后**不再停留** `dwell_time_s`。
其余配置与原实验完全相同:`MissionConfig(max_mission_time_s={args.max_time:g}, solver=<规划器>,
planner_seed=<种子>)`,USBL 15 s / 单跳 2 s / 规划周期 30 s / 停留 10 s / Leader 等待判据 A·C·D 全开。

## 重跑了什么
| 实验 | 臂 | 次数 |
|---|---|---|
| 实验2(Exp B) | vrp(= ROCS-U,规划器 exact) | 18 |
| 实验3(Exp C) | vrp × {{exact, greedy, nearest, random s0–s4}} | 18 × 8 = 144 |

实验2 的 vrp 臂与实验3 的 vrp_exact 是同一份配置(实验3 已验证逐位相同),只跑一次、两处共用。

## 没重跑什么(原样复制)
- twophase:序列里没有投影点,该开关无从生效;
- lawnmower:用自己的 `dwell_at_turn` 覆盖该字段;
- adaptive_n1 / adaptive_n3:不经过 Follower 队列。

## 复现前置检查
重跑前先以原配置(`dwell_at_projection=True`)跑 vrp exact,与
`tests/fixtures/exp3_exact_fingerprints.json` 逐位比对,18/18 一致后才开始重跑
⇒ 两版之间的差异只来自 `dwell_at_projection`。

## 目录
- `Exp2/<leaf>/arms_compare.csv` —— vrp 行为重跑值,其余四臂原样
- `Exp2/<leaf>/arms_compare.md` —— 原报告副本,**表内 vrp 为旧值**,以 csv 为准
- `Exp2/arms_summary.md` —— `18_summarise_arms.py` 产出
- `ablation/<leaf>/ablation.csv` —— vrp_* 行为重跑值,twophase_* 原样
- `planner_ablation_summary.md` —— `22_summarise_planner_ablation.py` 产出
- 原始数据:`data/rerun_{TAG}/ablation/<leaf>/vrp_*.npz`,`data/rerun_{TAG}/arms/<leaf>/`
"""
    with open(os.path.join(args.out_logs, "README.md"), "w", encoding="utf-8") as f:
        f.write(txt)


if __name__ == "__main__":
    sys.exit(main())
