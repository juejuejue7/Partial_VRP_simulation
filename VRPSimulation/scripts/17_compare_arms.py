#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""17 — 四架構(五臂)の時間効率比較(D26/D27 拡張)。

`09_compare_methods.py`(三方法)を 5 本の腕に拡げたもの。**硬件は全部
「AUV x 3」に統一していない** —— 第 4 类的两个腕は機数そのものが比較軸なので、
むしろ同一機数で並べると意味が消える(見出しの表参照)。

    腕 id         配置                             編成
    vrp           MissionConfig                    1 Leader + 2 Follower(**並行**)
    twophase      TwoPhaseConfig(base=...)          同上(**逐次**)
    lawnmower     LawnmowerConfig(base=..., n=3)    3 台同質カメラ機(探査即観測)
    adaptive_n1   AdaptiveConfig(base=..., n=1)     1 台同質機(単機で探査と観測)
    adaptive_n3   AdaptiveConfig(base=..., n=3)     3 台同質機(North 分割・無協調)

⚠ `adaptive_n1` / `adaptive_n3` は `metrics.py` 上ではどちらも
  `SCENARIO_ADAPTIVE`(同一の `applies_to`)として登録される —— 4 元の
  `ALL_ARMS` はこの 2 行を 1 種類として数える。行ラベル(`run_id` / `_label`)
  で機数を区別する。

⚠ `LawnmowerResult.summary()` は跨方法表が要る派生量
  (`t_finish_s` / `t_per_target_s` / `fleet_distance_m` / `duty_*_frac` / …)
  を自前で計算しない —— `09_compare_methods.py` と同じ呼び出し側パッチが要る。
  本ファイルを触っているだけで `vrpsim/lawnmower.py` の実装は一切変更していない。

入力(合成場景): `data/scenarios/synth/<id>[_seed<k>]/world.npz`
                (`16_build_synth_scenarios.py` が事前に落盤したもの)
入力(実場景)  : `Bethmetory_data_process/scenarios.json` 経由の registry
出力: `logs/arms/<scenario>_seed<k>/arms_compare.{csv,md}`
      `data/arms/<scenario>_seed<k>/{mission,twophase,lawnmower,adaptive_n*}.npz`
      (`--no-figure` 省略時)`figures/arms/<scenario>_seed<k>/arms_compare.png`

運行:
  D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/17_compare_arms.py \
      --synth --scenario S0 --seed 0
  D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/17_compare_arms.py \
      --scenario mothra --max-time 40000
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import io
import json
import os
from dataclasses import asdict, replace
from typing import Any, Dict, List, Optional

import numpy as np

from vrpsim.adaptive import run_adaptive, save_adaptive_result  # noqa: E402
from vrpsim.contracts.adaptive import AdaptiveConfig  # noqa: E402
from vrpsim.contracts.config import DEFAULT_DATA_DIR, DEFAULT_FIGURE_DIR  # noqa: E402
from vrpsim.contracts.lawnmower import LawnmowerConfig  # noqa: E402
from vrpsim.contracts.metrics import (ALL_ARMS, BETTER_MARK,  # noqa: E402
                                      FAMILY_NAMES, SCENARIO_ADAPTIVE,
                                      SCENARIO_LAWNMOWER, SCENARIO_NAMES,
                                      SCENARIO_TWOPHASE, SCENARIO_VRP)
from vrpsim.contracts.mission import (STATUS_DWELL, STATUS_IDLE,  # noqa: E402
                                      STATUS_TRANSIT, MissionConfig)
from vrpsim.contracts.twophase import TwoPhaseConfig  # noqa: E402
from vrpsim.lawnmower import run_lawnmower, save_lawn_result  # noqa: E402
from vrpsim.mission import run_mission, save_result  # noqa: E402
from vrpsim.report import (metrics_visible_for, print_metric_table,  # noqa: E402
                           write_metric_csv, writable_path)
from vrpsim.twophase import run_twophase, save_twophase_result  # noqa: E402
from vrpsim.world import build_mothra_world, build_world_for_scenario  # noqa: E402

LOGS_DIR = os.path.join(os.path.dirname(DEFAULT_DATA_DIR), "logs")


# ======================================================================
# 場景ロード:合成場景は Task 4 の落盤(D25)、実場景は既存 registry(09 と同じ)
# ======================================================================
def load_world_for(args):
    if args.synth:
        from vrpsim.synth import synth_scenario_dir
        from vrpsim.world import load_world

        path = os.path.join(synth_scenario_dir(args.scenario, args.seed), "world.npz")
        return load_world(path)
    if args.scenario == "mothra":
        return build_mothra_world()
    return build_world_for_scenario(args.scenario)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="mothra",
                    help="合成場景 id(--synth 時,S0/S1/S2/S3/S5a/S5b)"
                         "または registry の場景 id(既定 mothra)")
    ap.add_argument("--max-time", type=float, default=40000.0,
                    help="仿真时限。09 用的 8000 对合成场景不够:S2 是 10 ha,"
                         "lawnmower 粗估 12000 s 以上")
    ap.add_argument("--synth", action="store_true",
                    help="从 data/scenarios/synth/ 读合成场景(而非真实场景 registry)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adaptive-n", type=int, nargs="*", default=[1, 3],
                    help="同质自適応 的机数,默认两档都跑")
    ap.add_argument("--mode-switch-time", type=float, default=100.0)
    ap.add_argument("--dwell", type=float, default=None,
                    help="観測停留 τd [s];缺省 = MissionConfig 默认值。五臂共用同一个 base,同时生效")
    ap.add_argument("--no-proj-dwell", action="store_true",
                    help="dwell_at_projection=False(只影响 vrp 臂;lawnmower 恒由 dwell_at_turn 决定)")
    ap.add_argument("--logs-dir", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--no-figure", action="store_true")
    return ap


# ======================================================================
# 复现命令(由实际用的参数生成,不手写 —— D24 的教训:手写必漂移)
# ======================================================================
def compare_command(args: argparse.Namespace) -> str:
    parts = ["$PY VRPSimulation/scripts/17_compare_arms.py",
            f"--scenario {args.scenario}"]
    if args.synth:
        parts.append("--synth")
    parts += [f"--seed {args.seed}",
             f"--max-time {args.max_time:g}",
             f"--mode-switch-time {args.mode_switch_time:g}",
             "--adaptive-n " + " ".join(str(n) for n in args.adaptive_n)]
    if args.dwell is not None:
        parts.append(f"--dwell {args.dwell:g}")
    if args.no_proj_dwell:
        parts.append("--no-proj-dwell")
    if args.no_figure:
        parts.append("--no-figure")
    return " ".join(parts)


# ======================================================================
# lawnmower 的跨方法派生量 —— 与 09_compare_methods.py 逐位相同的呼び出し側パッチ
# ======================================================================
# ⚠ `LawnmowerResult.summary()`(vrpsim/lawnmower.py)本身不算这些跨方法列
#   (t_finish_s / t_per_target_s / fleet_distance_m / duty_*_frac / 通信族)——
#   这不是本任务允许改的文件,故在**调用方**按与 09 完全相同的口径补齐。
def lawnmower_cross_method_metrics(res_lm) -> Dict[str, Any]:
    n_vis = int(res_lm.visited_mask.sum())
    tf = float(res_lm.t_complete_s)
    vt = res_lm.visit_time_s[res_lm.visited_mask]
    fleet = float(res_lm.per_vehicle_distance_m.sum())
    out: Dict[str, Any] = {
        "t_finish_s": tf,
        "t_per_target_s": tf / n_vis if n_vis else float("nan"),
        "t_observation_mean_s": float(vt.mean()) if vt.size else float("nan"),
        "t_observation_median_s": float(np.median(vt)) if vt.size else float("nan"),
        "t_observation_p90_s": (float(np.percentile(vt, 90)) if vt.size
                                else float("nan")),
        "per_follower_distance_m": [float(x) for x in res_lm.per_vehicle_distance_m],
        "leader_distance_m": 0.0,             # 没有 Leader
        "fleet_distance_m": fleet,            # 3 台之和就是艦隊総航程
        "distance_per_target_m": fleet / n_vis if n_vis else float("nan"),
        "duty_transit_frac": None, "duty_dwell_frac": None,
        "duty_idle_frac": None, "duty_productive_frac": None,
        "leader_hold_frac": None,
        "shadow_error_max_m": 0.0,
        "timed_out": False,       # run_lawnmower 超时时直接抛异常,能返回就没超时
        # ④ 通信コスト:**真的是 0,不是"不适用"**。测线在下水前算好。
        "n_comm_messages": 0, "channel_duty_frac": 0.0, "messages_per_target": 0.0,
    }
    keep = res_lm.t_s <= tf + 1e-9
    stt = res_lm.vehicle_status[keep]
    if stt.size:
        idle = float((stt == STATUS_IDLE).mean())
        out.update({"duty_transit_frac": float((stt == STATUS_TRANSIT).mean()),
                    "duty_dwell_frac": float((stt == STATUS_DWELL).mean()),
                    "duty_idle_frac": idle, "duty_productive_frac": 1.0 - idle})
    return out


# ======================================================================
# ② 稼働率脚注 —— 第 4 类独有的"模式切换"态没有 MetricSpec(R19 裁决)
# ======================================================================
# ⚠ 不给 `duty_switch_frac` 加契约条目:`applies_to=(SCENARIO_ADAPTIVE,)` 会被
#   `report.metrics_visible_for` 的子集判定(`set(scenarios) <= set(applies_to)`)
#   挡在四架構表外(四臂要求全部 4 个都在 applies_to 里,仍然不显示);
#   `applies_to=ALL_ARMS` 又会让它多出现在**三方法表**里,动到 ①②③ 已发布的
#   数字。故不碰 `contracts/metrics.py`,改在脚本侧紧跟着 ② 稼働率的表格后面
#   补一行脚注,数值全部从 `summary()` 的 `duty_switch_frac` / `n_excursions` /
#   `switch_time_total_s` / `mode_switch_time_s` 现算,不写死。
#   ⚠ 没有把它做成 `print_metric_table` 内部"卡在 ② 后面"的真正插入 ——
#   那需要复制它的私有分块/列宽渲染逻辑,等于制造第二份会漂移的拷贝
#   (与本轮③号问题同一类风险)。改为紧跟在**整张表**之后打印,并在文字里
#   点名"② 稼働率",效果等价,不新增维护面。
def adaptive_duty_switch_footnote(rows: List[Dict[str, Any]]) -> Optional[str]:
    adap = [r for r in rows if r["scenario"] == SCENARIO_ADAPTIVE]
    if not adap:
        return None
    lines = [
        "⚠ 同質自適応 的「移動 + 定点観測 + 待機」不足 100% —— 差额是**模式切换**"
        "(声呐层 ⟷ 相机层 的下潜/上浮),另外三类架构没有这个状态,故不在跨方法表内:"
    ]
    for r in adap:
        m = r["metrics"]
        n_veh = int(m.get("n_vehicles", 1))
        n_exc = int(m["n_excursions"])
        mst = float(m["mode_switch_time_s"])
        stt = float(m["switch_time_total_s"])
        tail = ""
        if n_veh > 1:
            # ⚠ n>1 时 `switch_time_total_s` 是**全队合计**、不是挂钟时长 ——
            #   它可以超过 `t_finish_s`(多台并行切换,时间线上是重叠的)。
            #   不点破这一点,读者会把它当矛盾:R19 复审点名要求补这句。
            tf = float(m.get("t_finish_s", float("nan")))
            over_note = (f";{stt:.1f} s > t_finish_s = {tf:.1f} s 属正常"
                        if np.isfinite(tf) and stt > tf else "")
            tail = f",{n_veh} 台合计,非挂钟时长{over_note}"
        lines.append(f"      {r['_label']}  切換 {m['duty_switch_frac']:.1%}   "
                     f"({n_exc} 次绕路 × 2 次切换 × {mst:.1f} s = {stt:.1f} s{tail})")
    lines.append("  这是第 4 类**最大的一笔开销**,不写出来会让稼働率一栏被读成"
                 "「它几乎不闲着所以很高效」。")
    return "\n".join(lines)


# ======================================================================
# 报告
# ======================================================================
def write_report(rows: List[Dict[str, Any]], path: str, args: argparse.Namespace
                 ) -> str:
    buf = io.StringIO()
    print("# 四架構(五臂)の時間効率比較\n", file=buf)
    print(f"場景 `{args.scenario}`" + (f"(seed {args.seed})" if args.synth else "")
          + f",仿真时限 {args.max_time:g} s,"
          f"mode_switch_time_s={args.mode_switch_time:g}\n", file=buf)
    print("| 腕 | 配置 | 编成 |", file=buf)
    print("|---|---|---|", file=buf)
    print("| `vrp` | MissionConfig | 1 Leader + 2 Follower,探査与観測並行 |", file=buf)
    print("| `twophase` | TwoPhaseConfig(base=...) | 同编成,逐次 |", file=buf)
    print("| `lawnmower` | LawnmowerConfig(base=..., n=3) | 3 台同质相机机 |", file=buf)
    for n in args.adaptive_n:
        detail = "既探又观" if n == 1 else "North 分段,机间无协调"
        print(f"| `adaptive_n{n}` | AdaptiveConfig(base=..., n={n}) | "
              f"{n} 台同质,{detail} |", file=buf)
    print("", file=buf)
    print("⚠ `adaptive_n*` 各行在 `metrics.py` 里都登记为 `SCENARIO_ADAPTIVE`"
          "(同一套 `applies_to`),用行标签区分机数。\n", file=buf)

    bad = [r for r in rows if not r["metrics"].get("coverage") == 1.0]
    if bad:
        print(f"⚠ 未全覆盖 {len(bad)} 个腕:{[r['run_id'] for r in bad]} —— "
              "它们的 t_complete_s 是 nan,时间列要连同 visited 一起读。\n", file=buf)
    to = [r for r in rows if r["metrics"].get("timed_out")]
    if to:
        print(f"⚠ **超时未终止** {len(to)} 个腕:{[r['run_id'] for r in to]} —— "
              "结果不可信,不是「跑得慢」而是「没跑完」。请把 `--max-time` 调大。\n",
              file=buf)

    print("## 对比表\n", file=buf)
    print("```", file=buf)
    print_metric_table(rows, fh=buf, scenarios=ALL_ARMS)
    print("```\n", file=buf)
    note = adaptive_duty_switch_footnote(rows)
    if note:
        print(note + "\n", file=buf)

    print("## 指标定义(仅列本表用到的、四架構都适用的)\n", file=buf)
    specs = metrics_visible_for(ALL_ARMS)
    for fam, fam_name in FAMILY_NAMES.items():
        ss = [m for m in specs if m.family == fam]
        if not ss:
            continue
        print(f"### {fam_name}\n", file=buf)
        print("| 指标 | 単位 | 方向 | 公式 | 定义 |", file=buf)
        print("|---|---|---|---|---|", file=buf)
        for m in ss:
            d = m.definition.replace("\n", " ").replace("|", "\\|")
            print(f"| **{m.label_zh}** `{m.key}` | {m.unit} | "
                  f"{BETTER_MARK[m.better]} | `{m.formula}` | {d} |", file=buf)
        print("", file=buf)

    print("## 重跑(复现)\n", file=buf)
    print("```bash", file=buf)
    print("PY=D:/nixingxing/Anaconda/envs/auv_py310/python.exe", file=buf)
    print(compare_command(args), file=buf)
    print("```\n", file=buf)

    path = writable_path(path)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(buf.getvalue())
    return path


# ======================================================================
# 图:5 臂の観測完了本数の推移(--no-figure で省略可)
# ======================================================================
def plot_arms(visit_times: Dict[str, np.ndarray], n_targets: int, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 5.5))
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#66a61e", "#e6ab02"]
    for c, (label, vt) in zip(colors, visit_times.items()):
        v = np.sort(vt[np.isfinite(vt)])
        if v.size:
            ax.step(v, np.arange(1, v.size + 1), where="post", color=c, label=label)
    ax.axhline(n_targets, color="0.4", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Targets observed")
    ax.legend(fontsize=9, loc="lower right", frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _cfg_dict(cfg) -> Dict[str, Any]:
    """配置落盘用:dataclass → dict,去掉体积大且各臂相同的场景配置 `sim`。"""
    d = asdict(cfg)
    d.pop("sim", None)
    if isinstance(d.get("base"), dict):
        d["base"].pop("sim", None)
    return d


# ======================================================================
def main() -> None:
    args = build_parser().parse_args()
    run_tag = f"{args.scenario}_seed{args.seed}"
    data_dir = args.data_dir or os.path.join(DEFAULT_DATA_DIR, "arms", run_tag)
    logs_dir = args.logs_dir or os.path.join(LOGS_DIR, "arms", run_tag)
    fig_dir = os.path.join(DEFAULT_FIGURE_DIR, "arms", run_tag)
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    print(f"[1/{2 + len(args.adaptive_n)}] 构建场景 {args.scenario}"
          + (f"(synth seed={args.seed})" if args.synth else ""))
    mw = load_world_for(args)
    print(f"  世界 {mw.world.x_max_m:.0f}x{mw.world.y_max_m:.0f} m, "
          f"目标 {mw.dataset.n} 个")

    base = MissionConfig(max_mission_time_s=args.max_time)
    if args.dwell is not None:
        base = replace(base, dwell_time_s=float(args.dwell))
    if args.no_proj_dwell:
        base = replace(base, dwell_at_projection=False)
    arm_cfgs: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    visit_times: Dict[str, np.ndarray] = {}
    step = 1

    # ---------- 1. 局部VRP(提案) ----------
    step += 1
    print(f"[{step}] vrp(局部VRP,並行)…", end="", flush=True)
    arm_cfgs["vrp"] = _cfg_dict(base)
    res_vrp = run_mission(base, mw)
    s_vrp = res_vrp.summary()
    print(f" 観測 {s_vrp['visited']}/{s_vrp['n_targets']}  収工 {s_vrp['t_finish_s']:.1f}s")
    save_result(res_vrp, os.path.join(data_dir, "mission.npz"))
    rows.append({"run_id": "vrp", "scenario": SCENARIO_VRP,
                 "_label": SCENARIO_NAMES[SCENARIO_VRP], "metrics": s_vrp})
    visit_times["vrp"] = res_vrp.visit_time_s

    # ---------- 2. 二段式全局VRP ----------
    step += 1
    print(f"[{step}] twophase(二段式,逐次)…", end="", flush=True)
    cfg_2p = TwoPhaseConfig(base=base)
    arm_cfgs["twophase"] = _cfg_dict(cfg_2p)
    res_2p = run_twophase(cfg_2p, mw)
    s_2p = res_2p.summary()
    print(f" 観測 {s_2p['visited']}/{s_2p['n_targets']}  収工 {s_2p['t_finish_s']:.1f}s")
    save_twophase_result(res_2p, os.path.join(data_dir, "twophase.npz"))
    rows.append({"run_id": "twophase", "scenario": SCENARIO_TWOPHASE,
                 "_label": SCENARIO_NAMES[SCENARIO_TWOPHASE], "metrics": s_2p})
    visit_times["twophase"] = res_2p.visit_time_s

    # ---------- 3. lawnmower ----------
    step += 1
    print(f"[{step}] lawnmower(3 台全覆盖)…", end="", flush=True)
    cfg_lm = LawnmowerConfig(base=base, n_vehicles=3)
    arm_cfgs["lawnmower"] = dict(_cfg_dict(cfg_lm),
                                 vehicle_cfg_dwell_at_projection=cfg_lm.vehicle_cfg.dwell_at_projection)
    res_lm = run_lawnmower(cfg_lm, mw)
    s_lm = dict(res_lm.summary())
    s_lm.update(lawnmower_cross_method_metrics(res_lm))
    print(f" 観測 {s_lm['visited']}/{s_lm['n_targets']}  収工 {s_lm['t_finish_s']:.1f}s")
    save_lawn_result(res_lm, os.path.join(data_dir, "lawnmower.npz"))
    rows.append({"run_id": "lawnmower", "scenario": SCENARIO_LAWNMOWER,
                 "_label": SCENARIO_NAMES[SCENARIO_LAWNMOWER], "metrics": s_lm})
    visit_times["lawnmower"] = res_lm.visit_time_s

    # ---------- 4/5. 同质自適応(N=1 / N=3,或 --adaptive-n 指定的其它机数) ----
    for n in args.adaptive_n:
        step += 1
        print(f"[{step}] adaptive_n{n}(同质自適応,n={n})…", end="", flush=True)
        cfg_a = AdaptiveConfig(base=base, n_vehicles=n,
                               mode_switch_time_s=args.mode_switch_time)
        arm_cfgs[f"adaptive_n{n}"] = _cfg_dict(cfg_a)
        res_a = run_adaptive(cfg_a, mw)
        s_a = res_a.summary()
        print(f" 観測 {s_a['visited']}/{s_a['n_targets']}  収工 {s_a['t_finish_s']:.1f}s")
        save_adaptive_result(res_a, os.path.join(data_dir, f"adaptive_n{n}.npz"))
        run_id = f"adaptive_n{n}"
        rows.append({"run_id": run_id, "scenario": SCENARIO_ADAPTIVE,
                     "_label": f"{SCENARIO_NAMES[SCENARIO_ADAPTIVE]}(n={n})",
                     "metrics": s_a})
        visit_times[run_id] = res_a.visit_time_s

    # ---------- 汇总 ----------
    print(f"\n[汇总] 五臂对比(只列 {len(rows)} 个腕都适用的指标)")
    print_metric_table(rows, scenarios=ALL_ARMS)
    note = adaptive_duty_switch_footnote(rows)
    if note:
        print()
        print(note)

    bad = [r for r in rows if r["metrics"]["coverage"] < 1.0]
    if bad:
        print(f"\n⚠ 未全覆盖 {len(bad)} 个腕:{[r['run_id'] for r in bad]}")
    to = [r for r in rows if r["metrics"].get("timed_out")]
    if to:
        print(f"⚠ 超时未终止 {len(to)} 个腕:{[r['run_id'] for r in to]} —— "
              "结果不可信,请把 --max-time 调大。")

    cfg_p = os.path.join(logs_dir, "config.json")
    with open(cfg_p, "w", encoding="utf-8") as f:
        json.dump({"command": compare_command(args), "arms": arm_cfgs},
                  f, ensure_ascii=False, indent=2, default=str)
    csv_p = write_metric_csv(rows, os.path.join(logs_dir, "arms_compare.csv"),
                             lead_cols=("run_id", "scenario"), scenarios=ALL_ARMS)
    md_p = write_report(rows, os.path.join(logs_dir, "arms_compare.md"), args)
    outs = [csv_p, md_p]
    if not args.no_figure:
        fig_p = os.path.join(fig_dir, "arms_compare.png")
        plot_arms(visit_times, int(rows[0]["metrics"]["n_targets"]), fig_p)
        outs.append(fig_p)

    print()
    for p in outs:
        print(f"  {p}  ({os.path.getsize(p) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
