"""五臂版 methods_compare 图(`scripts/20_plot_arms_methods_compare.py`)的受入。

钉两件事:
1. `adaptive_n1` 的均衡两列**结构上不存在**(单机)—— 不许画成 0 长度的柱。
   09 的 `or 0.0` 在 3 臂时无害,搬到 5 臂就会把「只有一台车」画成「完美均衡」。
2. 学会発表口径:图内不出现中日文字(与 `test_compare_methods.py` 同一条)。

⚠ `data/` 与 `figures/` 均被 .gitignore,故全部用构造数据,不读落盘结果。
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from vrpsim.contracts.metrics import (SCENARIO_ADAPTIVE, SCENARIO_LAWNMOWER,
                                      SCENARIO_TWOPHASE, SCENARIO_VRP)


def _load_script(name: str):
    import importlib.util
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sd = os.path.join(root, "scripts")
    if sd not in sys.path:
        sys.path.insert(0, sd)
    spec = importlib.util.spec_from_file_location(
        name.replace(".py", "").replace(".", "_"), os.path.join(sd, name))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


PLT20 = _load_script("20_plot_arms_methods_compare.py")

_ARMS = (("vrp", SCENARIO_VRP), ("twophase", SCENARIO_TWOPHASE),
         ("lawnmower", SCENARIO_LAWNMOWER), ("adaptive_n1", SCENARIO_ADAPTIVE),
         ("adaptive_n3", SCENARIO_ADAPTIVE))


def _rows():
    imb = {"vrp": (0.065, 0.043), "twophase": (0.003, 0.133), "lawnmower": (0.0, 0.007),
           "adaptive_n1": (None, None), "adaptive_n3": (0.725, 0.485)}
    return [{"run_id": rid, "scenario": sc, "metrics": {
        "n_targets": 22, "visited": 22, "t_finish_s": 1000.0 * (i + 1),
        "load_imbalance_distance_frac": imb[rid][0],
        "load_imbalance_time_frac": imb[rid][1]}} for i, (rid, sc) in enumerate(_ARMS)]


def _visits():
    return {rid: np.linspace(100.0 * (i + 1), 1000.0 * (i + 1), 22)
            for i, (rid, _) in enumerate(_ARMS)}


def test_structurally_absent_imbalance_is_not_drawn_as_a_zero_bar(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.axes import Axes

    drawn = []
    orig = Axes.barh

    def spy(self, y, width, *a, **kw):
        drawn.append(list(width))
        return orig(self, y, width, *a, **kw)

    monkeypatch.setattr(Axes, "barh", spy)
    PLT20.plot_arms_methods(_rows(), _visits(), str(tmp_path / "m.png"))

    assert len(drawn) == 2, "距離 / 稼働時間 两组柱"
    # 5 臂里只有 4 臂有值;adaptive_n1 不进柱列表。lawnmower 的距離是**真 0**,要画。
    assert [len(w) for w in drawn] == [4, 4]
    assert drawn[0] == [0.065, 0.003, 0.0, 0.725]
    assert os.path.getsize(tmp_path / "m.png") > 5000


def test_adaptive_labels_carry_the_vehicle_count_from_run_id():
    from vrpsim.contracts.metrics import SCENARIO_NAMES_EN

    labels = [PLT20.arm_label_en(r) for r in _rows()]
    assert labels[3] == f"{SCENARIO_NAMES_EN[SCENARIO_ADAPTIVE]} (n=1)"
    assert labels[4] == f"{SCENARIO_NAMES_EN[SCENARIO_ADAPTIVE]} (n=3)"
    assert all(l.isascii() for l in labels)


def test_method_renames_apply_to_figure_labels_only():
    """人工指定:提案 → "ROCS-U"(2026-09-18),其余 "VRP" → "planning"(2026-09-14);契约名不动。"""
    from vrpsim.contracts.metrics import SCENARIO_NAMES_EN

    labels = [PLT20.arm_label_en(r) for r in _rows()]
    assert labels[0] == "ROCS-U (proposed)"
    assert labels[1] == "Two-phase global planning"
    assert not any("VRP" in l for l in labels)
    # 契约侧仍是 VRP(09 等已发布的图与报告不受影响)
    assert "VRP" in SCENARIO_NAMES_EN[SCENARIO_VRP]
    assert "VRP" in SCENARIO_NAMES_EN[SCENARIO_TWOPHASE]


def test_figure_carries_no_cjk_text():
    import ast
    import inspect
    import textwrap

    CJK = ((0x3000, 0x9FFF), (0xFF00, 0xFFEF))

    def has_cjk(t):
        return any(any(lo <= ord(ch) <= hi for lo, hi in CJK) for ch in t)

    for fn in (PLT20.plot_arms_methods, PLT20.arm_label_en):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        body = tree.body[0].body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)):
            body = body[1:]
        bad = [n.value for stmt in body for n in ast.walk(stmt)
               if isinstance(n, ast.Constant) and isinstance(n.value, str)
               and has_cjk(n.value)]
        assert not bad, f"{fn.__name__} 的图内文字含中日文: {bad}"


def test_default_arms_drop_single_vehicle_adaptive(tmp_path, monkeypatch):
    """人工指定(2026-09-14):出图默认去掉 `adaptive_n1`,其余 4 臂按总表列序。"""
    assert PLT20.DEFAULT_ARMS == ("vrp", "twophase", "lawnmower", "adaptive_n3")

    leaf = "X_seed0"
    d = tmp_path / "logs" / "Exp2" / leaf
    d.mkdir(parents=True)
    cols = ("run_id", "scenario", "n_targets", "visited", "t_finish_s",
            "load_imbalance_distance_frac", "load_imbalance_time_frac")
    with open(d / "arms_compare.csv", "w", encoding="utf-8-sig", newline="") as fh:
        fh.write(",".join(cols) + "\n")
        for r in _rows():
            m = r["metrics"]
            dd, tt = m["load_imbalance_distance_frac"], m["load_imbalance_time_frac"]
            fh.write(",".join([r["run_id"], r["scenario"], "22", "22", str(m["t_finish_s"]),
                               "" if dd is None else str(dd),
                               "" if tt is None else str(tt)]) + "\n")
    monkeypatch.setattr(PLT20, "SIM_ROOT", str(tmp_path))

    assert [r["run_id"] for r in PLT20.load_rows(leaf)] == list(PLT20.DEFAULT_ARMS)
    # 显式画回时:CSV 空格读成 None(结构上不存在),不是 0
    full = PLT20.load_rows(leaf, tuple(a for a, _ in PLT20.ARMS))
    n1 = next(r for r in full if r["run_id"] == "adaptive_n1")["metrics"]
    assert n1["load_imbalance_distance_frac"] is None
    assert n1["load_imbalance_time_frac"] is None


def test_visit_times_are_cross_checked_against_the_csv(tmp_path, monkeypatch):
    """npz 与 CSV 对不上时必须当场报错,不能静默画一张错图。"""
    leaf = "X_seed0"
    d = tmp_path / "arms" / leaf
    d.mkdir(parents=True)
    rows = _rows()
    for (rid, fname), r in zip(PLT20.ARMS, rows):
        vt = _visits()[rid]
        if rid == "twophase":
            vt = vt.copy()
            vt[0] = np.nan                     # 少一个観測 ⇒ 21 != CSV 的 22
        np.savez(d / fname, visit_time_s=vt)
    monkeypatch.setattr(PLT20, "DEFAULT_DATA_DIR", str(tmp_path))
    with pytest.raises(SystemExit, match="twophase"):
        PLT20.load_visit_times(leaf, rows)
