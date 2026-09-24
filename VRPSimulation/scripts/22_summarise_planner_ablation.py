#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""22 — 実験3 汇总:健康表 / 分解表(vs ③ ④ⁿ³)/ 2×2 析因(vs ②)/ 鲁棒性符号检验。

输入: logs/ablation/<leaf>/ablation.csv(21 产出)
      logs/arms/<leaf>/arms_compare.csv 的 lawnmower / adaptive_n3 行(实验2,不重跑)
输出: logs/planner_ablation_summary.md
口径全部在 vrpsim/ablation.py(spec §5),本脚本不新造任何口径。
"""
from __future__ import annotations

import _bootstrap  # noqa: F401

import csv
import os
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from vrpsim import ablation  # noqa: E402
from vrpsim.contracts.config import DEFAULT_DATA_DIR  # noqa: E402

LOGS_DIR = os.path.join(os.path.dirname(DEFAULT_DATA_DIR), "logs")
NAIVE = ("greedy", "nearest", "random")
BASELINES = (("lawnmower", "③ lawnmower"), ("adaptive_n3", "④ⁿ³ 同質自適応"))
SCEN_ORDER = ("S5b", "S5a", "S0", "S1", "S2", "S3")


def _read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _f(v: str) -> float:
    return float(v) if v not in ("", None) else float("nan")


def _ok(row: Dict[str, str]) -> bool:
    return _f(row["coverage"]) >= 1.0 and row.get("timed_out", "False") != "True"


def load_cells():
    """cells[leaf][(arch, planner)] = {metric: value}(random 取 5 种子均值);
    ok[leaf][(arch, planner)] = 全部种子都全覆盖且未超时;base[leaf][arm] = {metric: value};
    base_ok[leaf][arm] = 基线(③/④ⁿ³)那一行是否全覆盖且未超时(同 _ok 口径,spec §5.1)。"""
    missing = [leaf for _, _, leaf in ablation.INSTANCES
               if not os.path.exists(os.path.join(LOGS_DIR, "ablation", leaf, "ablation.csv"))]
    if missing:
        raise FileNotFoundError(f"缺少 ablation.csv,共 {len(missing)} 个 leaf:{', '.join(missing)}")

    cells, ok, base, base_ok = {}, {}, {}, {}
    for spec_id, _seed, leaf in ablation.INSTANCES:
        rows = _read_csv(os.path.join(LOGS_DIR, "ablation", leaf, "ablation.csv"))
        acc = defaultdict(list)
        for r in rows:
            acc[(r["arch"], r["planner"])].append(r)
        cells[leaf], ok[leaf] = {}, {}
        for key, rs in acc.items():
            cells[leaf][key] = {m: float(np.mean([_f(r[m]) for r in rs])) for m in ablation.METRICS}
            ok[leaf][key] = all(_ok(r) for r in rs)
        arms = {r["run_id"]: r for r in _read_csv(os.path.join(LOGS_DIR, "arms", leaf,
                                                                "arms_compare.csv"))}
        base[leaf] = {arm: {m: _f(arms[arm].get(m, "")) for m in ablation.METRICS}
                      for arm, _ in BASELINES}
        base_ok[leaf] = {arm: _ok(arms[arm]) for arm, _ in BASELINES}
    return cells, ok, base, base_ok


def _scen(leaf: str) -> str:
    return leaf.split("_seed")[0]


def _fmt(v: Optional[float], frac: bool) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:+.2%}" if frac else f"{v:+.1f}"


def main() -> None:
    cells, ok, base, base_ok = load_cells()
    out: List[str] = ["# 実験3 规划器消融汇总(D28)\n",
                      "spec:`docs/superpowers/specs/2026-09-25-planner-ablation-design.md`。"
                      "口径全部取自 `vrpsim/ablation.py`,指标取自 `contracts/metrics.py`,不新造。\n"]

    # ---- 健康表 ----
    out.append("## ⓪ 健康表(覆盖率 100% 且未超时 = ✓)\n")
    keys = [(a, p) for a in ablation.ARCHS for p in ablation.PLANNERS]
    out.append("| 实例 | " + " | ".join(f"{a}/{p}" for a, p in keys) + " |")
    out.append("|---" * (len(keys) + 1) + "|")
    for _, _, leaf in ablation.INSTANCES:
        out.append(f"| `{leaf}` | " + " | ".join("✓" if ok[leaf][k] else "⚠" for k in keys) + " |")
    out.append("")

    by_scen = defaultdict(list)
    for _, _, leaf in ablation.INSTANCES:
        by_scen[_scen(leaf)].append(leaf)

    def mean(leaves, getter):
        return float(np.mean([getter(l) for l in leaves]))

    # ---- 分解表(vs ③ / ④ⁿ³)----
    # 每个 p 的健康实例集不同(取决于 vrp/p、vrp/exact、该基线三者是否都健康),
    # 因此 T 不能只报一份(共用会取到最后一个 p 的值)—— 每个 p 单独报 T 与 n(健康实例数)。
    for m in ablation.METRICS:
        frac = m in ablation.FRACTION_METRICS
        out.append(f"## ① 分解 `{m}`(规划器占比 = P_p/T;场景级均值之比)\n")
        out.append("| 场景 | 基线 | " + " | ".join(f"T/A/P/占比 ({p})" for p in NAIVE) + " |")
        out.append("|---|---|" + "---|" * len(NAIVE))
        for s in SCEN_ORDER:
            for arm, label in BASELINES:
                if frac and arm == "adaptive_n3":
                    out.append(f"| {s} | {label} | " + " | ".join("—" for _ in NAIVE)
                               + " |  (D27:均衡族不适用于 adaptive)")
                    continue
                cols = []
                for p in NAIVE:
                    leaves = [l for l in by_scen[s]
                              if ok[l][("vrp", p)] and ok[l][("vrp", "exact")] and base_ok[l][arm]]
                    if not leaves:
                        cols.append("⚠ 无健康实例")
                        continue
                    d = ablation.decompose(mean(leaves, lambda l: base[l][arm][m]),
                                           mean(leaves, lambda l: cells[l][("vrp", "exact")][m]),
                                           mean(leaves, lambda l: cells[l][("vrp", p)][m]),
                                           fraction=frac)
                    sh = ("—" if d.share is None or not np.isfinite(d.share)
                          else f"{d.share:.0%}")
                    cols.append(f"{_fmt(d.total, frac)} / {_fmt(d.arch, frac)} / "
                               f"{_fmt(d.planner, frac)} / {sh} (n={len(leaves)})")
                out.append(f"| {s} | {label} | " + " | ".join(cols) + " |")
        out.append("")

    # ---- 2×2 析因(vs ②)----
    for m in ablation.METRICS:
        frac = m in ablation.FRACTION_METRICS
        out.append(f"## ② 2×2 析因 `{m}`(架构主效应 / 规划器主效应 / 交互项)\n")
        out.append("| 场景 | " + " | ".join(p for p in NAIVE) + " |")
        out.append("|---|" + "---|" * len(NAIVE))
        for s in SCEN_ORDER:
            cols = []
            for p in NAIVE:
                need = [("vrp", "exact"), ("vrp", p), ("twophase", "exact"), ("twophase", p)]
                leaves = [l for l in by_scen[s] if all(ok[l][k] for k in need)]
                if not leaves:
                    cols.append("⚠")
                    continue
                g = {k: mean(leaves, lambda l, k=k: cells[l][k][m]) for k in need}
                f = ablation.factorial(g[need[0]], g[need[1]], g[need[2]], g[need[3]])
                cols.append(" / ".join(_fmt(f[x], frac)
                                       for x in ("arch_main", "planner_main", "interaction"))
                           + f" (n={len(leaves)})")
            out.append(f"| {s} | " + " | ".join(cols) + " |")
        out.append("")

    # ---- 鲁棒性 ----
    out.append("## ③ 鲁棒性:退化比 D = m(arch,p)/m(arch,exact),成对符号检验(18 实例)\n")
    out.append("wins = D(①,p) < D(②,p)。结论须 greedy 与 random 方向一致(nearest 在 ② 退化为 East 切分,不单独作证)。"
               "② exact 自带约 2% OR-Tools 挂钟噪声(R26 ⑦)。\n")
    out.append("| 指标 | 规划器 | wins | losses | ties | p 值 | D(①) 中位 | D(②) 中位 |")
    out.append("|---|---|---|---|---|---|---|---|")
    for m in ablation.ROBUSTNESS_METRICS:
        for p in NAIVE:
            need = [("vrp", "exact"), ("vrp", p), ("twophase", "exact"), ("twophase", p)]
            leaves = [l for _, _, l in ablation.INSTANCES if all(ok[l][k] for k in need)]
            d1 = [cells[l][("vrp", p)][m] / cells[l][("vrp", "exact")][m] for l in leaves]
            d2 = [cells[l][("twophase", p)][m] / cells[l][("twophase", "exact")][m] for l in leaves]
            r = ablation.sign_test(d1, d2)
            out.append(f"| `{m}` | {p} | {r['wins']} | {r['losses']} | {r['ties']} | "
                       f"{r['p_value']:.4f} | {np.median(d1):.3f} | {np.median(d2):.3f} |")
    out.append("")
    out.append("⚠ ② exact 本批次重跑,与 `logs/arms_summary.md` 的差异来自 OR-Tools 挂钟预算(R26 ⑦),非本次改动。\n")

    path = os.path.join(LOGS_DIR, "planner_ablation_summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print(f"→ {path}")


if __name__ == "__main__":
    main()
