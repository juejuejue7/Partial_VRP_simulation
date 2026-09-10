#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""19 — 五臂对比实验(D25 合成场景)的 **AUV 轨迹图**,六个代表实例各出一张。

输入 : VRPSimulation/data/arms/<leaf>/{mission,twophase,lawnmower,
                                       adaptive_n1,adaptive_n3}.npz
       VRPSimulation/data/scenarios/synth/<scenario>/world.npz  (目标点位置)
       VRPSimulation/logs/arms/<leaf>/arms_compare.csv          (面板标题指标)
输出 : VRPSimulation/figures/arms_tracks/<leaf>.png

人工明确要求(本次交付的边界)
================================================================================
本次是**合成数据**,轨迹图**不画**地形/水深底图、**不画**概率场热力图 ——
纯平面 + 标出目标点位置即可。五个面板对应五条对比臂:

    ① 局部VRP(提案)   = mission.npz       (Leader 测线 + 2 台 Follower)
    ② 二段式全局VRP    = twophase.npz      (同上,阶段串行)
    ③ Lawnmower 基线   = lawnmower.npz     (3 台同质机,无 Leader)
    ④ⁿ¹ 自适应(N=1)   = adaptive_n1.npz   (1 台,按 vehicle_mode 分段上色)
    ④ⁿ³ 自适应(N=3)   = adaptive_n3.npz   (3 台,同上)

目录命名两套体系不一致(这是本任务最容易踩的坑,`_resolve_scenario_dir`
专门处理):`data/arms/` 下叶子名带 `_seed0`(如 `S0_seed0`),
`data/scenarios/synth/` 下**确定性场景不带**(`S0`/`S5a`/`S5b`),
**补点场景带**(`S1_seed0`…)。一律先用 `os.path.isdir` 试探,不臆测。

④ 面板的"梳子"形与齿数核对
================================================================================
`vehicle_mode` 把逐拍状态分成三类,单车(N=1)按此分段上色:
    MODE_SURVEY              → 探査(沿测线主干),一色实线
    MODE_OBSERVE + MODE_RETURN → 離線観測绕路(每个目标一次),另一色实线
    MODE_DESCEND / MODE_ASCEND → 车原地不动(下潜/上浮切换),画一个小 marker,
                                 **不画成线**(画线会在原地拉出一个退化的点线段,
                                 且会被误读成"移动")
一段"绕路"前后各夹一次切换 marker,视觉上呈**梳子形**:测线主干 + 每个目标
一根绕路齿 + 齿根切换标记。绕路齿数(= 每次绕路开一次下潜,数原始
`MODE_DESCEND` 游程数)理论上应等于该实例的 `n_excursions`(npz 自带,已被
"链长>1"的情形自然折算),本脚本把两者的一致性作为断言核对(不一致时打印
实测计数,不覆盖/不静默)。

N>1(④ⁿ³)按**车**分色 + 线型区分模式(人工裁决 2026-09-11):单纯按模式
三类上色时,N=3 的三台车在单测线场景里全部压在同一条 East 值上,三条线
完全重叠成一条,读者看不出"三台车各管一段"这个 ④ⁿ³ 与 ④ⁿ¹ 的**唯一区别**
(也是它快一倍的原因)。故 N>1 时:每台车一个基色(与 ③ 同一套
`FOLLOWER_COLORS`),探査段=该车基色实线,绕路段=该车基色虚线,切换点仍是
黑色 marker(不按车分色 —— 切换点本身的车归属已经由它所在的实线/虚线颜色
表达)。另在各车 North 分段边界(`i * x_max_m / n_vehicles`)画浅灰虚线 +
段号,灰度打印下也能看出分段。N=1 时不受影响,维持原双色方案。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import csv
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.lines as mlines  # noqa: E402

from vrpsim.contracts.adaptive import (MODE_SURVEY, MODE_DESCEND,  # noqa: E402
                                        MODE_OBSERVE, MODE_ASCEND, MODE_RETURN)
from vrpsim.contracts.config import DEFAULT_DATA_DIR, DEFAULT_FIGURE_DIR  # noqa: E402
from vrpsim.contracts.mission import MissionConfig  # noqa: E402
from vrpsim.contracts.style import DEFAULT_STYLE  # noqa: E402
from vrpsim.viz import plot_leader_track, use_cjk_font  # noqa: E402
from vrpsim.windows import leader_track  # noqa: E402
from vrpsim.world import load_world  # noqa: E402

SIM_ROOT = os.path.dirname(DEFAULT_DATA_DIR)

# 六个代表实例(人工指定)。
LEAVES = ["S0_seed0", "S1_seed0", "S2_seed0", "S3_seed0", "S5a_seed0", "S5b_seed0"]

# 五臂:(npz 文件名, 面板标题, arms_compare.csv 里的 run_id)
ARMS = [
    ("mission.npz", "① 局部VRP(提案)", "vrp"),
    ("twophase.npz", "② 二段式全局VRP", "twophase"),
    ("lawnmower.npz", "③ Lawnmower(等距同质)", "lawnmower"),
    ("adaptive_n1.npz", "④ⁿ¹ 自适应(N=1)", "adaptive_n1"),
    ("adaptive_n3.npz", "④ⁿ³ 自适应(N=3)", "adaptive_n3"),
]

LEADER_COLOR = DEFAULT_STYLE.leader_color
FOLLOWER_COLORS = DEFAULT_STYLE.follower_colors
TYPE_STYLE = DEFAULT_STYLE.type_style          # {"chimney": ("o", c), "mound": ("^", c)}
MARKER_EDGE = DEFAULT_STYLE.marker_edge_color
TARGET_SIZE = DEFAULT_STYLE.target_marker_size
TRAJ_LW = DEFAULT_STYLE.traj_linewidth

# ④ 面板三类配色(与 Leader/Follower 配色区分开,避免混认)。
SURVEY_COLOR = "#4c78a8"       # 探査(沿测线)
EXCURSION_COLOR = "#e45756"    # 離線観測绕路(観測 + 返回)
SWITCH_COLOR = "#3a3a3a"       # 模式切换(下潜/上浮)marker


def _resolve_scenario_dir(leaf: str) -> str:
    """`data/arms/<leaf>` → `data/scenarios/synth/<?>` 的目录名对照。

    两套目录命名不一致:确定性场景(S0/S5a/S5b)在 scenarios 侧不带 `_seed0`
    后缀,补点场景(S1/S2/S3)带。一律先按原名试探,不存在再退化去掉后缀,
    不臆测哪个场景属于哪一类。
    """
    direct = os.path.join(DEFAULT_DATA_DIR, "scenarios", "synth", leaf)
    if os.path.isdir(direct):
        return direct
    stripped = leaf[:-len("_seed0")] if leaf.endswith("_seed0") else leaf
    alt = os.path.join(DEFAULT_DATA_DIR, "scenarios", "synth", stripped)
    if os.path.isdir(alt):
        return alt
    raise SystemExit(f"两种目录名都找不到场景世界:{direct} / {alt}")


def _read_metrics(leaf: str) -> dict:
    """读 `arms_compare.csv`,按 run_id 建索引,供面板标题取 t_complete_s。"""
    path = os.path.join(SIM_ROOT, "logs", "arms", leaf, "arms_compare.csv")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["run_id"]: r for r in rows}


def _plot_targets(ax, mw) -> None:
    """标出目标点位置(chimney/mound 双重编码),不画底图/概率场。"""
    ds = mw.dataset
    for t_name in sorted(set(ds.type_.tolist())):
        marker, color = TYPE_STYLE.get(t_name, ("s", "#e87ba4"))
        sel = ds.type_ == t_name
        ax.scatter(ds.targets_ned[sel, 1], ds.targets_ned[sel, 0],
                   marker=marker, color=color, s=TARGET_SIZE,
                   edgecolor=MARKER_EDGE, linewidth=0.8, zorder=8, label=t_name)


def _setup_panel(ax, mw, title: str) -> None:
    ax.set_xlim(0.0, mw.world.y_max_m)
    ax.set_ylim(0.0, mw.world.x_max_m)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("East [m]", fontsize=7)
    ax.tick_params(labelsize=6)


def _plot_multi_vehicle(ax, pos: np.ndarray) -> None:
    """③(与①②的 Follower 部分共用):逐车画逐拍轨迹,一车一色。"""
    n_veh = pos.shape[1]
    for k in range(n_veh):
        c = FOLLOWER_COLORS[k % len(FOLLOWER_COLORS)]
        ax.plot(pos[:, k, 1], pos[:, k, 0], "-", color=c, linewidth=TRAJ_LW,
                zorder=5, label=f"AUV{k}")


def _mode_class(mode: np.ndarray) -> np.ndarray:
    """把 vehicle_mode 折算成三类:0=survey, 1=excursion(observe+return), 2=switch。"""
    cls = np.full(mode.shape, -1, dtype=np.int64)
    cls[mode == MODE_SURVEY] = 0
    cls[(mode == MODE_OBSERVE) | (mode == MODE_RETURN)] = 1
    cls[(mode == MODE_DESCEND) | (mode == MODE_ASCEND)] = 2
    if np.any(cls < 0):
        raise SystemExit(f"vehicle_mode 出现未知取值:{np.unique(mode[cls < 0])}")
    return cls


def _plot_adaptive_vehicle(ax, pos: np.ndarray, mode: np.ndarray, *,
                           base_color: "str | None" = None) -> int:
    """按 vehicle_mode 分段上色画一台车;返回本车的绕路(excursion)**齿数**。

    分段(上色用):对 `cls`(survey/excursion/switch 三类折算)做游程编码,
    survey/excursion 各段画线,switch 段(下潜/上浮期间车不动)在该段起点画
    一个 marker,不画线。

    `base_color`:
      - None(N=1 时用)—— survey/excursion 各用固定的 `SURVEY_COLOR`/
        `EXCURSION_COLOR`(与车无关的模式两色方案)。
      - 给定颜色(N>1 时用,传该车的 `FOLLOWER_COLORS[k]`)—— **按车分色**:
        survey 段 = 该车基色实线,excursion 段 = 该车基色**虚线**(人工裁决
        2026-09-11:N>1 时多台车共用同一条测线,单纯按模式上色会让所有车的
        探査段压成同一条线,看不出"按车分段"这个 ④ⁿ³ 相对 ④ⁿ¹ 的关键差异)。
        switch marker 仍固定用 `SWITCH_COLOR`(黑色)—— 车的归属已经由它前后
        相接的实线/虚线颜色表达,marker 本身不需要再分色。

    ⚠ 实测发现原始 mode 序列是 SURVEY→DESCEND→OBSERVE→ASCEND→RETURN→SURVEY
    (ASCEND 夹在 OBSERVE 与 RETURN **之间**,不是在 RETURN 之后)——与人工消息
    描述的"DESCEND/ASCEND 各一次夹住整段 OBSERVE+RETURN"不同。这导致
    OBSERVE 与 RETURN 在 `cls` 折算后是**两段不相邻**的 excursion 游程,
    若直接数 cls==excursion 的游程数,每次绕路会被数成 2,与 `n_excursions`
    正好差 2 倍(六个代表实例逐一核对,S0: 44 vs 22,S5b: 12 vs 6 …)。
    故"齿数"改为数**原始 MODE_DESCEND 游程数**(每次绕路只开一次下潜),
    与 npz 自带的 `n_excursions` 定义对齐,不受这一发现影响
    ——上色分段本身仍按 cls 三类进行,只是计数口径分开。
    """
    survey_c = base_color if base_color is not None else SURVEY_COLOR
    excursion_c = base_color if base_color is not None else EXCURSION_COLOR
    excursion_ls = "--" if base_color is not None else "-"

    cls = _mode_class(mode)
    n = len(cls)
    n_teeth = int(np.sum((mode[:-1] != MODE_DESCEND) & (mode[1:] == MODE_DESCEND)))
    if len(mode) and mode[0] == MODE_DESCEND:
        n_teeth += 1
    i = 0
    while i < n:
        j = i
        while j + 1 < n and cls[j + 1] == cls[i]:
            j += 1
        c = cls[i]
        if c == 0:
            ax.plot(pos[i:j + 1, 1], pos[i:j + 1, 0], "-", color=survey_c,
                    linewidth=TRAJ_LW, zorder=4)
        elif c == 1:
            ax.plot(pos[i:j + 1, 1], pos[i:j + 1, 0], excursion_ls, color=excursion_c,
                    linewidth=TRAJ_LW, zorder=5)
        else:  # switch:原地不动,画点不画线
            ax.plot(pos[i, 1], pos[i, 0], "o", color=SWITCH_COLOR,
                    markersize=4.0, zorder=6)
        i = j + 1
    return n_teeth


def _draw_segment_boundaries(ax, x_max_m: float, n_vehicles: int) -> None:
    """N>1 时,在各车 North 分段边界画浅灰虚线 + 段号(灰度打印也能看出分段)。

    分段边界严格等分 `x_max_m`(与任务分配的 `_owns` 归属谓词一致 —— 车 k
    负责 `North ∈ [k*x_max/n, (k+1)*x_max/n)`,S0_seed0 的 `visit_by` 实测
    核对过这一点,见 task-11 报告)。
    """
    for i in range(1, n_vehicles):
        b = x_max_m * i / n_vehicles
        ax.axhline(b, color="#aaaaaa", linestyle=":", linewidth=0.8, zorder=1)
        ax.text(1.0, b, f"{i-1}|{i}", fontsize=5, color="#888888",
                ha="left", va="bottom", zorder=1)


def _adaptive_legend_handles():
    """N=1 用:模式两色方案的图例。"""
    return [
        mlines.Line2D([], [], color=SURVEY_COLOR, lw=TRAJ_LW, label="探査(survey)"),
        mlines.Line2D([], [], color=EXCURSION_COLOR, lw=TRAJ_LW,
                      label="離線観測绕路(observe+return)"),
        mlines.Line2D([], [], color=SWITCH_COLOR, marker="o", linestyle="None",
                      markersize=4.0, label="模式切换(descend/ascend)"),
    ]


def _adaptive_legend_handles_multi(n_veh: int):
    """N>1 用:颜色=车、线型=模式 的两段式图例。"""
    handles = [mlines.Line2D([], [], color=FOLLOWER_COLORS[k % len(FOLLOWER_COLORS)],
                             lw=TRAJ_LW, label=f"AUV{k}") for k in range(n_veh)]
    handles += [
        mlines.Line2D([], [], color="#555555", lw=TRAJ_LW, linestyle="-",
                      label="探査(实线)"),
        mlines.Line2D([], [], color="#555555", lw=TRAJ_LW, linestyle="--",
                      label="绕路(虚线)"),
        mlines.Line2D([], [], color=SWITCH_COLOR, marker="o", linestyle="None",
                      markersize=4.0, label="模式切换"),
    ]
    return handles


def plot_one(leaf: str) -> dict:
    """画一个实例的五臂对比图,返回 {"png": 路径, "teeth": {arm: 齿数}}。"""
    scen_dir = _resolve_scenario_dir(leaf)
    mw = load_world(os.path.join(scen_dir, "world.npz"))
    metrics = _read_metrics(leaf)
    # ⚠ Leader 测线用 `leader_track` **重建**,而非读 npz 里的逐拍
    #   `leader_north_m/east_m`。本批实例全部 100% 覆盖、Leader 走完整条测线
    #   ⇒ 两者逐点重合,图上无差别。但**若将来画一个超时未终止的 run**,
    #   重建线会画出**完整的计划测线**,而实际 Leader 只走到一半 ——
    #   那时必须改读 npz 的逐拍位置,否则图会撒谎。(npz 里确实有
    #   leader_north_m / leader_east_m / leader_psi / leader_holding。)
    track = leader_track(mw.world, MissionConfig().window_width_m)

    aspect = mw.world.x_max_m / mw.world.y_max_m       # North/East,竖长比
    panel_w = min(3.2, 16.0 / aspect)                  # 高不超过约 16 in
    fig_w = 5 * panel_w + 1.2
    fig_h = panel_w * aspect + 1.4

    fig, axes = plt.subplots(1, 5, figsize=(fig_w, fig_h))

    teeth = {}
    for ax, (fname, label, run_id) in zip(axes, ARMS):
        d = np.load(os.path.join(DEFAULT_DATA_DIR, "arms", leaf, fname),
                    allow_pickle=False)
        t_complete = float(metrics[run_id]["t_complete_s"])
        title = f"{label}\nt_complete={t_complete:.0f} s"
        _setup_panel(ax, mw, title)
        _plot_targets(ax, mw)

        if fname in ("mission.npz", "twophase.npz"):
            plot_leader_track(ax, track, color=LEADER_COLOR, label="Leader 测线")
            # mission.npz 的逐拍轨迹键是 follower_pos,twophase.npz 是 vehicle_pos ——
            # 两者键名不同但语义相同(2 台 Follower 的 (T,2,2) 位置)。
            pos = d["follower_pos"] if fname == "mission.npz" else d["vehicle_pos"]
            _plot_multi_vehicle(ax, pos)
            ax.legend(fontsize=6, loc="upper right", framealpha=0.85)
        elif fname == "lawnmower.npz":
            _plot_multi_vehicle(ax, d["vehicle_pos"])
            ax.legend(fontsize=6, loc="upper right", framealpha=0.85)
        else:  # adaptive_n1 / adaptive_n3
            pos_all = d["vehicle_pos"]
            mode_all = d["vehicle_mode"]
            n_veh = pos_all.shape[1]
            per_vehicle = n_veh > 1
            if per_vehicle:
                _draw_segment_boundaries(ax, mw.world.x_max_m, n_veh)
            n_ex = 0
            for k in range(n_veh):
                bc = FOLLOWER_COLORS[k % len(FOLLOWER_COLORS)] if per_vehicle else None
                n_ex += _plot_adaptive_vehicle(ax, pos_all[:, k, :], mode_all[:, k],
                                               base_color=bc)
            teeth[fname] = n_ex
            n_excursions_npz = int(d["n_excursions"]) if "n_excursions" in d.files else None
            if n_excursions_npz is not None and n_ex != n_excursions_npz:
                print(f"  ⚠ {leaf}/{fname}: 画图数出的绕路段数 {n_ex} != "
                      f"npz 自带 n_excursions {n_excursions_npz}")
            handles = (_adaptive_legend_handles_multi(n_veh) if per_vehicle
                      else _adaptive_legend_handles())
            ax.legend(handles=handles, fontsize=5.5, loc="upper right", framealpha=0.85)
        d.close()

    axes[0].set_ylabel("North [m]", fontsize=7)
    fig.suptitle(f"{leaf} — 五臂 AUV 轨迹对比", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    out_dir = os.path.join(DEFAULT_FIGURE_DIR, "arms_tracks")
    os.makedirs(out_dir, exist_ok=True)
    out_p = os.path.join(out_dir, f"{leaf}.png")
    fig.savefig(out_p, dpi=200, facecolor="white")
    plt.close(fig)
    return {"png": out_p, "teeth": teeth}


def main() -> None:
    use_cjk_font()
    n_targets_expect = {"S0_seed0": 22, "S1_seed0": 44, "S2_seed0": 44,
                        "S3_seed0": 44, "S5a_seed0": 11, "S5b_seed0": 6}
    for leaf in LEAVES:
        print(f"== {leaf} ==")
        result = plot_one(leaf)
        print(f"  {result['png']}")
        expect = n_targets_expect[leaf]
        for fname, teeth in result["teeth"].items():
            flag = "OK" if teeth == expect else "MISMATCH"
            print(f"  {fname}: 绕路齿数={teeth}  目标数={expect}  [{flag}]")


if __name__ == "__main__":
    main()
