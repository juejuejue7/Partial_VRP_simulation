#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""16 — 构建全部合成场景(D25)并落盘。

用法:
  python VRPSimulation/scripts/16_build_synth_scenarios.py
  python VRPSimulation/scripts/16_build_synth_scenarios.py --scenario S1 --seeds 0 1 2

输出:data/scenarios/synth/<id>[_seed<k>]/world.npz
      补点场景(S1/S2/S3)各 5 个 seed;确定性场景(S0/S5a/S5b)各 1 个。
      合计 3*5 + 3 = 18 个实例。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import os

import numpy as np

from vrpsim.contracts.mission import MissionConfig
from vrpsim.contracts.synth import SYNTH_SCENARIOS, spec_by_id
from vrpsim.synth import build_synth_world, synth_scenario_dir
from vrpsim.windows import leader_track
from vrpsim.world import load_world, save_world

DEFAULT_SEEDS = (0, 1, 2, 3, 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default=None,
                    help="只建这一个;缺省建全部 6 个")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS))
    args = ap.parse_args()

    specs = ([spec_by_id(args.scenario)] if args.scenario
             else list(SYNTH_SCENARIOS))
    swath = MissionConfig().window_width_m
    total = 0
    print(f"{'场景':>5} {'seed':>5} {'N x E':>12} {'点数':>5} {'密度/ha':>8} "
          f"{'車道':>4} {'最近邻min':>9}  路径")
    for spec in specs:
        seeds = [0] if spec.n_new_clusters == 0 else args.seeds
        for seed in seeds:
            mw = build_synth_world(spec, seed)
            outdir = synth_scenario_dir(spec.scenario_id, seed)
            os.makedirs(outdir, exist_ok=True)
            path = os.path.join(outdir, "world.npz")
            save_world(mw, path)

            back = load_world(path)
            if not (np.array_equal(back.field, mw.field)
                    and np.array_equal(back.dataset.targets_ned,
                                       mw.dataset.targets_ned)):
                raise SystemExit(f"{path} save/load 未逐位复现 —— 中止")

            ds = mw.dataset
            T = ds.targets_ned
            D = np.hypot(T[:, 0:1] - T[:, 0], T[:, 1:2] - T[:, 1])
            np.fill_diagonal(D, np.inf)
            area_ha = mw.world.x_max_m * mw.world.y_max_m / 1e4
            lanes = len(leader_track(mw.world, swath)) // 2
            print(f"{spec.scenario_id:>5} {seed:>5} "
                  f"{mw.world.x_max_m:>6.0f}x{mw.world.y_max_m:<5.0f} "
                  f"{ds.n:>5} {ds.n / area_ha:>8.2f} {lanes:>4} "
                  f"{D.min():>9.2f}  {outdir}")
            total += 1
    print(f"\n共 {total} 个实例。")


if __name__ == "__main__":
    main()
