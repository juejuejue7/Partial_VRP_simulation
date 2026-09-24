#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""21a — 实验3 开工前:固化 ① exact 的逐位指纹(spec §6.1)。

必须在改动 planner / mission 之前、于当前 HEAD 上运行。两件事:
  1. 对 data/arms/<leaf>/mission.npz(实验2 落盘)算指纹;
  2. 在当前代码上重跑 ① exact,算指纹,与 1 逐位比对 ——
     确认"当前代码能复现实验2 落盘",否则基线本身就不可信,立即停。
比对全部一致 ⇒ 写 tests/fixtures/exp3_exact_fingerprints.json(入库)。

运行: D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/21a_capture_exact_baseline.py
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import json
import os
import sys
import tempfile

from vrpsim import ablation  # noqa: E402
from vrpsim.contracts.config import DEFAULT_DATA_DIR  # noqa: E402
from vrpsim.contracts.mission import MissionConfig  # noqa: E402
from vrpsim.mission import run_mission, save_result  # noqa: E402


def main() -> int:
    fixture = {}
    bad = []
    with tempfile.TemporaryDirectory() as tmp:
        for spec_id, seed, leaf in ablation.INSTANCES:
            landed = os.path.join(DEFAULT_DATA_DIR, "arms", leaf, "mission.npz")
            if not os.path.exists(landed):
                print(f"✗ {leaf}: 缺实验2 落盘 {landed}")
                return 2
            fp_landed = ablation.mission_fingerprint(landed)
            mw = ablation.load_instance_world(spec_id, seed)
            res = run_mission(MissionConfig(max_mission_time_s=40000.0), mw)
            p = os.path.join(tmp, leaf, "mission.npz")
            save_result(res, p)
            diff = ablation.compare_fingerprints(fp_landed, ablation.mission_fingerprint(p))
            print(f"{'✓' if not diff else '✗'} {leaf}" + (f"  不一致键 {diff}" if diff else ""))
            if diff:
                bad.append((leaf, diff))
            fixture[leaf] = fp_landed
    if bad:
        print(f"\n✗ {len(bad)} 个实例当前代码复现不了实验2 落盘 —— 基线不可信,停,提交 A0。")
        return 1
    os.makedirs(os.path.dirname(ablation.FINGERPRINT_FIXTURE), exist_ok=True)
    with open(ablation.FINGERPRINT_FIXTURE, "w", encoding="utf-8") as f:
        json.dump(fixture, f, indent=1, sort_keys=True)
    print(f"\n✓ 18/18 一致,已写 {ablation.FINGERPRINT_FIXTURE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
