#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""20 — 五臂对比实验的 `methods_compare.png`(学会発表口径,`09_compare_methods.py` 的图拓展到多臂)。

⚠ 默认只画 4 臂:**去掉 `adaptive_n1`**(人工指定 2026-09-14,见 `DEFAULT_ARMS`);
  `--arms` 可显式画回。下文关于 `adaptive_n1` 的处理在画回时仍生效。

版式沿用 09 的人工指定(2026-08-15):
  (a) 只留两面 —— 左 = 観測完了本数の推移,右 = 負荷均衡(距離 vs 稼働時間)。
  (b) 图内文字**全部英文**:方法名取 `SCENARIO_NAMES_EN`,y 轴取 `MetricSpec.axis_label("en")`。
  (c) 无子图标题;字号 x2.5。

**只读已落盘的结果,不重跑、不重算任何指标**:
  逐目标観測時刻  ← data/arms/<leaf>/{mission,twophase,lawnmower,adaptive_n1,adaptive_n3}.npz
                    的 `visit_time_s`
  負荷均衡两列    ← logs/Exp2/<leaf>/arms_compare.csv(`17_compare_arms.py` 的产出)
输出:figures/arms/<leaf>/methods_compare.png

⚠ 版式上与 09 的不同(纯排版,不涉口径):右面改为横向柱(见 `FIG_SIZE_ARMS` 注释);
  凡例位置依赖数据(见左面凡例处注释)。
⚠ 右面三处与 09 的三方法图不同,都是 5 臂带进来的口径(见 logs/arms_summary.md 口径 a/b/c):
  1. `adaptive_n1` 的两列在 CSV 里是**空**(单机没有机间均衡,`summary()` 不产出这两个键)。
     09 的 `or 0.0` 会把它画成一根 0 高度的柱 = 「完美均衡」—— 这里改画 `N/A` 文字,不画柱。
  2. `lawnmower` 的距離不均衡是**真 0**(等宽分带),柱高为 0 看不见,故每根柱都标数值。
  3. `adaptive_n3` 的不均衡是 North 三等分、无协调的**副产物**,不是均衡算法的输出;
     它把 y 轴撑到 70% 以上,别的柱被压矮 —— 同样靠数值标注兜底,不改用对数轴(0 无法上对数轴)。

运行:
  D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/20_plot_arms_methods_compare.py
  D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/20_plot_arms_methods_compare.py --leaf S1_seed0
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import math
import os
import textwrap
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from vrpsim.contracts.config import DEFAULT_DATA_DIR, DEFAULT_FIGURE_DIR  # noqa: E402
from vrpsim.contracts.metrics import SCENARIO_ADAPTIVE  # noqa: E402

SIM_ROOT = os.path.dirname(DEFAULT_DATA_DIR)

# 五臂:(run_id, npz 文件名)。顺序 = arms_summary.md 各表的列序。
ARMS: Tuple[Tuple[str, str], ...] = (
    ("vrp", "mission.npz"),
    ("twophase", "twophase.npz"),
    ("lawnmower", "lawnmower.npz"),
    ("adaptive_n1", "adaptive_n1.npz"),
    ("adaptive_n3", "adaptive_n3.npz"),
)
NPZ_BY_ARM: Dict[str, str] = dict(ARMS)
# 出图默认画哪几臂。人工指定(2026-09-14):**去掉 `adaptive_n1`**。
#   ⚠ 只是不上图,数据与 arms_summary.md 的表里仍保留该臂;要画回来用 `--arms`。
DEFAULT_ARMS: Tuple[str, ...] = ("vrp", "twophase", "lawnmower", "adaptive_n3")

# 线的颜色与线型。前三色与 09 的三方法图**逐位相同**(同一方法在新旧图里同色)。
# 第 4 类两臂同属一族 ⇒ 共用深灰,用线型区分机数:n=3 实线、n=1 虚线。
# ⚠ Dark2 各色的 OKLab 明度都在 0.58–0.63,再加 Dark2 的第 4/5 色(品红/草绿)时
#   在绿色弱模拟下与提案的青绿只差 ΔE≈1.7(分不开);深灰靠明度差拉开(ΔE≥15)。
ARM_STYLE: Dict[str, Tuple[str, str]] = {
    "vrp": ("#1b9e77", "-"),
    "twophase": ("#d95f02", "-"),
    "lawnmower": ("#7570b3", "-"),
    "adaptive_n1": ("#4d4d4d", "--"),
    "adaptive_n3": ("#4d4d4d", "-"),
}
BAR_COLORS: Tuple[str, str] = ("#7fb3d5", "#e59866")    # 距離 / 稼働時間,与 09 相同
MUTED_INK = "0.35"

FIG_FONT_SCALE: float = 2.5
FIG_LINE_SCALE: float = 2.4
# ⚠ 右面改为**横向**柱(09 是竖向):5 个方法名在 2.5x 下竖排放不下 ——
#   "Homogeneous" 一个词就约 2.4 in,竖排要把画布加到 26 in 以上(实测仍相撞),
#   而画布越宽,字在幻灯片上的**相对**大小越小(D20 踩过的同一个坑)。
#   横排后方法名在 y 轴上换行即可,画布反而比加宽方案窄。
FIG_SIZE_ARMS: Tuple[float, float] = (21.0, 7.6)
FIG_WIDTH_RATIOS: Tuple[float, float] = (1.3, 1.0)


# ======================================================================
# 读盘
# ======================================================================
def _float_or_none(s: str) -> Optional[float]:
    """CSV 空格 = 该臂**结构上没有这个量**(不是 0),保留为 None。"""
    s = (s or "").strip()
    return None if s == "" else float(s)


def load_rows(leaf: str, arms: Tuple[str, ...] = DEFAULT_ARMS) -> List[Dict[str, Any]]:
    path = os.path.join(SIM_ROOT, "logs", "Exp2", leaf, "arms_compare.csv")
    with open(path, encoding="utf-8-sig", newline="") as fh:
        by_id = {r["run_id"]: r for r in csv.DictReader(fh)}
    rows: List[Dict[str, Any]] = []
    for run_id in arms:
        r = by_id[run_id]
        rows.append({"run_id": run_id, "scenario": r["scenario"], "metrics": {
            "n_targets": int(float(r["n_targets"])),
            "visited": int(float(r["visited"])),
            "t_finish_s": float(r["t_finish_s"]),
            "load_imbalance_distance_frac": _float_or_none(r["load_imbalance_distance_frac"]),
            "load_imbalance_time_frac": _float_or_none(r["load_imbalance_time_frac"]),
        }})
    return rows


def load_visit_times(leaf: str, rows: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """读 `visit_time_s`,并与 CSV 的 `visited` / `t_finish_s` 交叉核对(不一致即报错)。"""
    out: Dict[str, np.ndarray] = {}
    for r in rows:
        run_id, m = r["run_id"], r["metrics"]
        fname = NPZ_BY_ARM[run_id]
        with np.load(os.path.join(DEFAULT_DATA_DIR, "arms", leaf, fname),
                     allow_pickle=False) as d:
            vt = np.asarray(d["visit_time_s"], dtype=float)
        n_fin = int(np.isfinite(vt).sum())
        if n_fin != m["visited"]:
            raise SystemExit(f"{leaf}/{fname}: visit_time_s 有限值 {n_fin} 个 != "
                             f"CSV visited {m['visited']}")
        if n_fin and float(np.nanmax(vt)) > m["t_finish_s"] + 1e-6:
            raise SystemExit(f"{leaf}/{fname}: 最后観測时刻 {np.nanmax(vt):.1f} s > "
                             f"CSV t_finish_s {m['t_finish_s']:.1f} s")
        out[run_id] = vt
    return out


# ======================================================================
# 图
# ======================================================================
# 图内用语替换(人工指定,**仅本图**),按顺序逐条作用在契约英文名上:
#   1. 提案 "Local VRP" → "ROCS-U"(2026-09-18,人工改名:MCS-U → ROCS-U)⇒ "ROCS-U (proposed)"
#   2. 其余 "VRP" → "planning"(2026-09-14)⇒ 基线 "Two-phase global planning"
#   ⚠ 顺序不能换:先做 2 会把提案变成 "Local planning",1 就再也匹配不上。
#   ⚠ 不改契约 `SCENARIO_NAMES_EN` —— 那会连带 09 等已发布图与报告;这里在契约名上
#     做派生替换而不是整条手写,"(proposed)" 等其余部分仍取自契约。
FIG_TERM_SUBSTITUTIONS: Tuple[Tuple[str, str], ...] = (
    ("Local VRP", "ROCS-U"),
    ("VRP", "planning"),
)


def arm_label_en(row: Dict[str, Any]) -> str:
    from vrpsim.contracts.metrics import SCENARIO_NAMES_EN

    base = SCENARIO_NAMES_EN.get(row["scenario"], row["scenario"])
    for old, new in FIG_TERM_SUBSTITUTIONS:
        base = base.replace(old, new)
    if row["scenario"] == SCENARIO_ADAPTIVE:
        # 机数只编码在 run_id 里(`17_compare_arms.py` 的 `adaptive_n{n}` 约定)
        return f"{base} (n={row['run_id'].rsplit('_n', 1)[1]})"
    return base


def plot_arms_methods(rows: List[Dict[str, Any]], visit_times: Dict[str, np.ndarray],
                      path: str, *, font_scale: float = FIG_FONT_SCALE) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from vrpsim.contracts.metrics import METRIC_BY_KEY
    from vrpsim.contracts.style import DEFAULT_STYLE
    from vrpsim.viz import use_cjk_font

    st = DEFAULT_STYLE.scaled_fonts(font_scale)
    use_cjk_font(st.font_family)
    st.apply_rcparams()

    labels = [arm_label_en(r) for r in rows]
    lw = 1.9 * FIG_LINE_SCALE / 2.0
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE_ARMS,
                             gridspec_kw={"width_ratios": list(FIG_WIDTH_RATIOS)})

    # --- (a) 観測完了本数の推移 ------------------------------------------
    ax = axes[0]
    for r, lab in zip(rows, labels):
        v = np.sort(visit_times[r["run_id"]])
        v = v[np.isfinite(v)]
        if v.size:
            c, ls = ARM_STYLE[r["run_id"]]
            ax.step(v, np.arange(1, v.size + 1), where="post", color=c, linestyle=ls,
                    linewidth=lw, label=lab)
    n_t = rows[0]["metrics"]["n_targets"]
    ax.axhline(n_t, color="0.4", linestyle=":", linewidth=1.0 * FIG_LINE_SCALE / 2.0)
    ax.set_xlim(left=0.0)
    ax.set_xlabel("Time [s]", fontsize=st.font_size_label)
    ax.set_ylabel(METRIC_BY_KEY["visited"].axis_label("en"), fontsize=st.font_size_label)
    ax.tick_params(labelsize=st.font_size_tick)
    # ⚠ 凡例位置依赖数据:5 臂时轴内没有空角(n=1 的虚线会穿过右下角),只能放轴外;
    #   去掉 n=1 后右下角空出来,回到 09 的 lower right(S0 实测)。换场景时需重看一眼。
    ax.legend(fontsize=st.font_size_legend, loc="lower right", frameon=False,
              handlelength=2.0, labelspacing=0.25, borderaxespad=0.2)
    ax.grid(alpha=0.3)

    # --- (b) 負荷均衡:距離 vs 稼働時間(横向柱,方法顺序自上而下 = 左面凡例顺序) ----
    ax = axes[1]
    y = np.arange(len(rows))
    hb = 0.38
    sd = METRIC_BY_KEY["load_imbalance_distance_frac"]
    stm = METRIC_BY_KEY["load_imbalance_time_frac"]
    # y 轴翻转后 -hb/2 在上:每组内 距離 在上、稼働時間 在下,与凡例顺序一致
    series = ((sd, -hb / 2, BAR_COLORS[0]), (stm, +hb / 2, BAR_COLORS[1]))
    vals = [v for r in rows for m, _, _ in series
            if (v := r["metrics"].get(m.key)) is not None]
    top = max(vals + [0.0])
    pad = max(top, 1e-9) * 0.012
    for m, dy, c in series:
        ys = [yi + dy for yi, r in zip(y, rows) if r["metrics"].get(m.key) is not None]
        ws = [r["metrics"][m.key] for r in rows if r["metrics"].get(m.key) is not None]
        ax.barh(ys, ws, hb, label=m.label_en, color=c, edgecolor="white", linewidth=2.0)
        for yi, w in zip(ys, ws):
            ax.text(w + pad, yi, f"{w * 100:.1f}%", ha="left", va="center",
                    fontsize=st.font_size_annotation, color=MUTED_INK)
    # 结构上不存在的量:写 N/A,不画 0 长度的柱(0 会被读成「完美均衡」)
    for yi, r in zip(y, rows):
        if r["metrics"].get(sd.key) is None and r["metrics"].get(stm.key) is None:
            ax.text(pad, yi, "N/A", ha="left", va="center",
                    fontsize=st.font_size_annotation, color=MUTED_INK)
    ax.set_yticks(y)
    # width=15:让 "global planning" 留在一行("Two-phase / global planning" 两行而非三行)
    # break_on_hyphens=False:不许把缩写 "ROCS-U" 折成 "ROCS-" / "U"
    ax.set_yticklabels(["\n".join(textwrap.wrap(l, width=15, break_on_hyphens=False))
                        for l in labels],
                       fontsize=st.font_size_tick)
    ax.set_ylim(len(rows) - 0.5, -0.5)       # 翻转:提案在最上
    ax.set_xlabel("Load imbalance (max - min) / max [%]", fontsize=st.font_size_label)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.tick_params(labelsize=st.font_size_tick)
    if top > 0:
        ax.set_xlim(0.0, top * 1.22)        # 给最长柱的数值标注留位
    # 右上角空:最上两组(提案 / 二段式)的柱都短
    ax.legend(fontsize=st.font_size_legend, loc="upper right", frameon=False,
              labelspacing=0.25)
    ax.grid(alpha=0.3, axis="x")
    ax.set_axisbelow(True)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=st.dpi, bbox_inches="tight")
    plt.close(fig)


# ======================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leaf", default="S0_seed0",
                    help="data/arms/ 与 logs/Exp2/ 下的实例目录名(默认 S0_seed0 = Mothra 基础场景)")
    ap.add_argument("--arms", nargs="+", choices=[a for a, _ in ARMS],
                    default=list(DEFAULT_ARMS),
                    help="上图的臂(默认去掉 adaptive_n1,人工指定 2026-09-14)")
    args = ap.parse_args()

    rows = load_rows(args.leaf, tuple(args.arms))
    vts = load_visit_times(args.leaf, rows)
    for r in rows:
        m = r["metrics"]
        dd, tt = m["load_imbalance_distance_frac"], m["load_imbalance_time_frac"]
        fmt = (lambda v: "—" if v is None or (isinstance(v, float) and math.isnan(v))
               else f"{v:.1%}")
        print(f"  {r['run_id']:12s} 観測 {m['visited']}/{m['n_targets']}  "
              f"最后観測 {np.nanmax(vts[r['run_id']]):7.1f} s  "
              f"t_finish {m['t_finish_s']:7.1f} s  距離不均衡 {fmt(dd):>6s}  "
              f"時間不均衡 {fmt(tt):>6s}")
    out = os.path.join(DEFAULT_FIGURE_DIR, "arms", args.leaf, "methods_compare.png")
    plot_arms_methods(rows, vts, out)
    print(f"  {out}  ({os.path.getsize(out) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
