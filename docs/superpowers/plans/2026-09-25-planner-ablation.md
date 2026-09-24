# 実験3 規划器消融 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 固定协作架构,只替换"池 + 起点 → 每台序列"的规划器,在实验2 的 18 个合成实例上跑 {① 局部VRP, ② 二段式} × {exact, greedy, nearest, random} 析因,量化实验2 中 ① 的优势有多少来自架构、多少来自局部VRP 规划器。

**Architecture:** 契约侧只加两样东西:`MissionConfig.solver` 的两个新取值 + `planner_seed`,以及可变的 `PlannerMemo`(逐拍记录 `first_seen_t_s`、粘滞 `owner`)。新文件 `naive_planner.py` 实现粘滞分配 + FIFO;`plan_round` / `run_twophase` 只在"求解"这一步按 `solver` 值分发,exact/greedy 代码路径一行不改。分析口径(分解、析因、符号检验)做成 `vrpsim/ablation.py` 里的纯函数,脚本 21/22 只做 I/O。

**Tech Stack:** Python 3.10(conda env `auv_py310`)、numpy、scipy(`binomtest`,已装 1.15.3)、pytest、OR-Tools(仅 ② exact)。解释器绝对路径 `D:/nixingxing/Anaconda/envs/auv_py310/python.exe`,工作目录 `VRPSimulation/`。

**Spec:** `docs/superpowers/specs/2026-09-25-planner-ablation-design.md`

## Global Constraints

- **工作分支 `numerical-sim`**。不推送远程,不动 `main`。
- **路径约定**:`python` / `pytest` 命令在 `VRPSimulation/` 下执行;`git add` / `git commit` 在仓库根执行(路径带 `VRPSimulation/` 前缀)。
- **① exact 在 18 实例上与实验2 结果逐位相同** —— 硬性验收(spec §6.1)。② exact **不**设不变性(spec §6.2)。
- exact / ortools / greedy 的代码路径**一行不改**;新增逻辑全部是旁路或 `solver ∈ {nearest, random}` 分支。
- **不改** `MissionResult.meta` / `TwoPhaseResult.meta` 的已有键(`meta_json` 进指纹);新数据只以**新增 npz 键**落盘。
- **不改** `msim/`、`contracts/metrics.py`、③ lawnmower、④ adaptive;不重跑 ③ ④。
- **不改** OR-Tools 终止条件。
- 契约文件(`vrpsim/contracts/*`)只由 A0 改;每个文件归属唯一(下表),禁止两处并行改同一文件。
- **不信自报**:每个任务结束必须贴出 pytest 实际输出。
- 现有基线 **400 passed / 1 skipped**,任何任务都不得让通过数下降。
- 新代码注释与 docstring 用**简体中文**。
- random 的哈希**不得**用 Python 内建 `hash`(受 `PYTHONHASHSEED` 影响),用 `hashlib.blake2b`。
- 固定常数(逐字照抄):random 种子 `0 1 2 3 4`;"—" 阈值 时间/距离类 `0.05 × |m(①,exact)|`、比例类 `0.01`;符号检验平局容差 `1e-9`;`--max-time 40000`(同 `17_compare_arms.py` 默认)。
- 18 实例(leaf 名同 `data/arms/`):`S0_seed0 S5a_seed0 S5b_seed0` + `S1/S2/S3 × seed0..4`。

### 文件归属

| 文件 | 动作 | 任务 | 归属 |
|---|---|---|---|
| `vrpsim/ablation.py` | 新建 | T1(指纹、实例表)、T7(分析函数) | 实现(评估) |
| `scripts/21a_capture_exact_baseline.py` | 新建 | T1 | 实现(评估) |
| `tests/fixtures/exp3_exact_fingerprints.json` | 新建(生成) | T1 | 实现(评估) |
| `vrpsim/contracts/planner_memo.py` | 新建 | T2 | A0 |
| `vrpsim/contracts/mission.py` | 改 | T2 | A0 |
| `vrpsim/contracts/DECISIONS.md` | 改 | T2、T8 | A0 |
| `vrpsim/naive_planner.py` | 新建 | T3 | 实现 |
| `vrpsim/planner.py`、`vrpsim/mission.py` | 改 | T4 | 实现 |
| `vrpsim/twophase.py` | 改 | T5 | 实现 |
| `scripts/21_run_planner_ablation.py` | 新建 | T6 | 实现(评估) |
| `scripts/22_summarise_planner_ablation.py` | 新建 | T7 | 实现(评估) |
| `tests/test_naive_planner.py` | 新建 | T2–T5 | A1 测试 |
| `tests/test_planner_ablation.py` | 新建 | T1、T6、T7 | A1 测试 |

> 与 spec §7 的差异(细化,不改口径):分析纯函数与指纹放进 `vrpsim/ablation.py` 以便单测;新增 `21a` 在改代码**之前**抓取 exact 基线指纹 —— 因 `data/` 被 `.gitignore`,不先固化指纹就无从证明"逐位不变"。

## Review Focus

1. **② 中从未被窗口揭示的目标**(`first_seen_t_s` 为 NaN):仍须被分配(② 按全局目标表分配),FIFO 排在最后,不崩、不丢。→ T3 `test_fifo_nan_first_seen_goes_last`、T5 `test_twophase_naive_assigns_every_target`
2. **同一拍被揭示的多个目标**:FIFO 平局按 `waypoint_id` 升序,不依赖 pool 下标顺序(合成场景 id 与下标不同序)。→ T3 `test_fifo_tie_broken_by_waypoint_id`
3. **nearest 等距**:取 id 小的 Follower。→ T3 `test_nearest_equidistant_picks_lower_id`
4. **不同 `PYTHONHASHSEED` 进程**:random 归属逐位相同。→ T3 `test_random_owner_independent_of_pythonhashseed`
5. **某台归属目标数 > `max_sequence_len`**:超出部分留在该台名下,下一轮仍归它(粘滞跨越截断与释放回池)。→ T4 `test_mission_owner_sticky_across_rounds`

---

### Task 1: 在改任何代码之前固化 ① exact 的指纹基线

**Files:**
- Create: `VRPSimulation/vrpsim/ablation.py`
- Create: `VRPSimulation/scripts/21a_capture_exact_baseline.py`
- Create: `VRPSimulation/tests/fixtures/exp3_exact_fingerprints.json`(脚本生成)
- Test: `VRPSimulation/tests/test_planner_ablation.py`

**Interfaces:**
- Produces:
  - `ablation.INSTANCES: Tuple[Tuple[str, int, str], ...]` —— `(spec_id, seed, leaf)`,18 项
  - `ablation.load_instance_world(spec_id: str, seed: int) -> MothraWorld`
  - `ablation.mission_fingerprint(npz_path: str) -> Dict[str, str]` —— 键 → sha256 十六进制
  - `ablation.compare_fingerprints(base: Dict[str,str], new: Dict[str,str]) -> List[str]` —— 返回不一致的键(只比 `base` 中存在的键)
  - `ablation.FINGERPRINT_FIXTURE: str` —— fixture 绝对路径

- [ ] **Step 1: 写失败测试**

`VRPSimulation/tests/test_planner_ablation.py`:

```python
"""実験3 规划器消融的受入(spec 2026-09-25-planner-ablation-design.md)。

⚠ `data/` 被 .gitignore:依赖落盘场景的测试在缺数据时 skip,不伪造通过。
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from vrpsim import ablation


def test_instances_are_the_eighteen_of_experiment_2():
    leaves = [leaf for _, _, leaf in ablation.INSTANCES]
    assert len(leaves) == 18 == len(set(leaves))
    assert leaves[:3] == ["S0_seed0", "S5a_seed0", "S5b_seed0"]
    for s in ("S1", "S2", "S3"):
        assert [f"{s}_seed{k}" for k in range(5)] == [l for l in leaves if l.startswith(s + "_")]


def test_fingerprint_ignores_wall_clock(tmp_path):
    """plan_stats 第 7 列 = solve_wall_s(挂钟),必须排除;其余任何一位变了都要报。"""
    ps = np.arange(18, dtype=float).reshape(2, 9)
    a = tmp_path / "a.npz"
    np.savez(a, t_s=np.arange(3.0), plan_stats=ps,
             meta_json=np.array(json.dumps({"k": 1})))
    (tmp_path / "a_assignments.json").write_text(json.dumps(
        {"summary": {"x": 1, "solve_wall_s_mean": 0.3},
         "plan_rounds": [{"pool_size": 3, "solve_wall_s": 0.1}],
         "assignments": []}), encoding="utf-8")
    fa = ablation.mission_fingerprint(str(a))

    ps2 = ps.copy(); ps2[:, 7] += 5.0
    b = tmp_path / "b.npz"
    np.savez(b, t_s=np.arange(3.0), plan_stats=ps2,
             meta_json=np.array(json.dumps({"k": 1})), first_seen_t_s=np.zeros(2))
    (tmp_path / "b_assignments.json").write_text(json.dumps(
        {"summary": {"x": 1, "solve_wall_s_mean": 9.9},
         "plan_rounds": [{"pool_size": 3, "solve_wall_s": 7.0}],
         "assignments": []}), encoding="utf-8")
    fb = ablation.mission_fingerprint(str(b))
    assert ablation.compare_fingerprints(fa, fb) == []      # 新增键不算差异

    ps3 = ps.copy(); ps3[0, 4] += 1.0                        # pool_size 变了
    np.savez(b, t_s=np.arange(3.0), plan_stats=ps3,
             meta_json=np.array(json.dumps({"k": 1})))
    assert ablation.compare_fingerprints(fa, ablation.mission_fingerprint(str(b))) == ["plan_stats"]
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_planner_ablation.py -v`
Expected: FAIL,`ImportError: cannot import name 'ablation'`

- [ ] **Step 3: 实现 `vrpsim/ablation.py`(本任务只含实例表与指纹)**

```python
"""[实验3] 规划器消融的公共件:实例表、逐位指纹、分析口径纯函数。

spec:docs/superpowers/specs/2026-09-25-planner-ablation-design.md
脚本 21a / 21 / 22 只做 I/O,口径全部在这里,便于单测。
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Tuple

import numpy as np

# (spec_id, seed, leaf);leaf 与 data/arms/、logs/arms/ 的目录名一致。
INSTANCES: Tuple[Tuple[str, int, str], ...] = (
    ("S0", 0, "S0_seed0"), ("S5a", 0, "S5a_seed0"), ("S5b", 0, "S5b_seed0"),
) + tuple((s, k, f"{s}_seed{k}") for s in ("S1", "S2", "S3") for k in range(5))

_HERE = os.path.dirname(os.path.abspath(__file__))
FINGERPRINT_FIXTURE = os.path.join(os.path.dirname(_HERE), "tests", "fixtures",
                                   "exp3_exact_fingerprints.json")

_PLAN_STATS_WALL_COL = 7      # plan_stats 列序见 mission.MissionResult.plan_stats


def load_instance_world(spec_id: str, seed: int):
    """读实验2 落盘的合成场景(同 17_compare_arms.py --synth)。"""
    from .synth import synth_scenario_dir
    from .world import load_world
    return load_world(os.path.join(synth_scenario_dir(spec_id, seed), "world.npz"))


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _drop_wall(obj):
    """递归删去键名含 'wall' 的项 —— 挂钟量,宿主机相关,不属于仿真结果。"""
    if isinstance(obj, dict):
        return {k: _drop_wall(v) for k, v in obj.items() if "wall" not in k}
    if isinstance(obj, list):
        return [_drop_wall(v) for v in obj]
    return obj


def mission_fingerprint(npz_path: str) -> Dict[str, str]:
    """`save_result` 产物的逐位指纹:npz 每个键一条 + assignments.json 一条 + timeline.csv 一条。

    唯一排除的是挂钟量(plan_stats 第 7 列、json 里键名含 'wall' 的项)。
    """
    out: Dict[str, str] = {}
    with np.load(npz_path, allow_pickle=False) as d:
        for k in sorted(d.files):
            a = np.ascontiguousarray(d[k])
            if k == "plan_stats" and a.ndim == 2 and a.shape[1] > _PLAN_STATS_WALL_COL:
                a = a.copy()
                a[:, _PLAN_STATS_WALL_COL] = 0.0
            out[k] = _sha(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    base = os.path.splitext(npz_path)[0]
    js = base + "_assignments.json"
    if os.path.exists(js):
        with open(js, encoding="utf-8") as f:
            obj = _drop_wall(json.load(f))
        out["assignments_json"] = _sha(json.dumps(obj, sort_keys=True,
                                                  ensure_ascii=False).encode("utf-8"))
    csv_p = base + "_timeline.csv"
    if os.path.exists(csv_p):
        with open(csv_p, "rb") as f:
            out["timeline_csv"] = _sha(f.read())
    return out


def compare_fingerprints(base: Dict[str, str], new: Dict[str, str]) -> List[str]:
    """不一致的键(只看 base 里有的键;new 多出的键 —— 如 first_seen_t_s —— 不算差异)。"""
    return sorted(k for k in base if new.get(k) != base[k])
```

- [ ] **Step 4: 跑测试确认通过**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_planner_ablation.py -v`
Expected: 2 passed

- [ ] **Step 5: 写 `scripts/21a_capture_exact_baseline.py`**

```python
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
```

- [ ] **Step 6: 运行脚本(约数分钟,① 全部走精确解)**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/21a_capture_exact_baseline.py`
Expected: 18 行 `✓`,末行 `✓ 18/18 一致`。**任一 `✗` ⇒ 停止整个计划,把输出提交 A0。**

- [ ] **Step 7: 加一条 fixture 存在性与形状测试,追加到 `tests/test_planner_ablation.py`**

```python
def test_exact_fingerprint_fixture_covers_all_instances():
    with open(ablation.FINGERPRINT_FIXTURE, encoding="utf-8") as f:
        fx = json.load(f)
    assert sorted(fx) == sorted(leaf for _, _, leaf in ablation.INSTANCES)
    for leaf, fp in fx.items():
        assert {"visit_time_s", "plan_stats", "meta_json", "assignments_json"} <= set(fp), leaf
```

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_planner_ablation.py -v`
Expected: 3 passed

- [ ] **Step 8: 全量回归 + 提交**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest -q`
Expected: `403 passed, 1 skipped`

```bash
git add VRPSimulation/vrpsim/ablation.py VRPSimulation/scripts/21a_capture_exact_baseline.py VRPSimulation/tests/fixtures/exp3_exact_fingerprints.json VRPSimulation/tests/test_planner_ablation.py
git commit -m "feat(exp3): 改代码前固化 ① exact 18 实例逐位指纹"
```

---

### Task 2: 契约 —— `solver` 新取值、`planner_seed`、`PlannerMemo`、D28(A0)

**Files:**
- Create: `VRPSimulation/vrpsim/contracts/planner_memo.py`
- Modify: `VRPSimulation/vrpsim/contracts/mission.py`(`solver` 行约 297;`__post_init__` 约 310)
- Modify: `VRPSimulation/vrpsim/contracts/DECISIONS.md`(在 `## 待裁决` 之前插入 D28)
- Test: `VRPSimulation/tests/test_naive_planner.py`

**Interfaces:**
- Produces:
  - `planner_memo.OWNER_NONE = -1`
  - `planner_memo.NAIVE_SOLVERS = ("nearest", "random")`
  - `planner_memo.ALL_SOLVERS = ("exact", "ortools", "greedy", "nearest", "random")`
  - `planner_memo.PlannerMemo(first_seen_t_s: np.ndarray[float], owner: np.ndarray[int32])`,
    `PlannerMemo.empty(n_targets: int) -> PlannerMemo`,
    `PlannerMemo.mark_seen(j: int, t_s: float) -> None`(仅在 NaN 时写入)
  - `MissionConfig.planner_seed: int = 0`;`MissionConfig(solver=<非 ALL_SOLVERS>)` 抛 `ValueError`

- [ ] **Step 1: 写失败测试** —— `VRPSimulation/tests/test_naive_planner.py`

```python
"""実験3 朴素规划器(nearest / random)与粘滞记忆的受入。spec §2、§8.2。"""
from __future__ import annotations

import numpy as np
import pytest

from vrpsim.contracts.mission import MissionConfig
from vrpsim.contracts.planner_memo import (ALL_SOLVERS, NAIVE_SOLVERS, OWNER_NONE,
                                           PlannerMemo)


def test_memo_empty_and_mark_seen_only_first_time():
    m = PlannerMemo.empty(3)
    assert np.isnan(m.first_seen_t_s).all()
    assert (m.owner == OWNER_NONE).all() and m.owner.dtype == np.int32
    m.mark_seen(1, 10.0)
    m.mark_seen(1, 20.0)                     # 第二次不覆盖
    assert m.first_seen_t_s[1] == 10.0


def test_solver_values_and_seed_default():
    assert ALL_SOLVERS == ("exact", "ortools", "greedy", "nearest", "random")
    assert NAIVE_SOLVERS == ("nearest", "random")
    assert MissionConfig().planner_seed == 0
    for s in ALL_SOLVERS:
        assert MissionConfig(solver=s).solver == s
    with pytest.raises(ValueError):
        MissionConfig(solver="auction")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_naive_planner.py -v`
Expected: FAIL,`ModuleNotFoundError: vrpsim.contracts.planner_memo`

- [ ] **Step 3: 新建 `vrpsim/contracts/planner_memo.py`**

```python
"""[第0层][A0 冻结 D28] 实验3 朴素规划器的粘滞记忆。

==================================================================
为什么需要记忆
==================================================================
D15 规定每轮把已下发未走到的队列尾**全部释放回池**、两台整体重规划。
exact / greedy 每轮有全局视角,重规划合理 —— **实时调整是局部VRP 的特征**。
朴素规划器若也无记忆地每轮重决策:random 每 15 s 重掷(抖动惩罚,虚增规划器贡献),
nearest 变成"滚动最近"(已不朴素)。人工裁决(D28):朴素规划器在目标**首次进入池**
那一轮决定归属,之后永不改;架构机制(释放回池/截断/投影/握手)原样保留。

==================================================================
两个字段
==================================================================
first_seen_t_s  目标首次落入 Leader 窗口的仿真时刻(逐拍记录,两架构同一物理事件)。
                对**所有**规划器都记录,纯旁路,不影响 exact / greedy 的任何决策。
owner           粘滞归属;只有 nearest / random 写入。

⚠ 本类是**可变**状态(与其它 frozen 契约不同),由任务循环独占持有、逐轮传入规划器。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from msim.contracts.types import FLOAT

OWNER_NONE = -1
NAIVE_SOLVERS = ("nearest", "random")
# "nearest" / "random" 是为消融而设的**朴素分配规则**,不是求解器;
# 沿用 `solver` 字段名只为不波及 D21/D24 与既有脚本。
ALL_SOLVERS = ("exact", "ortools", "greedy") + NAIVE_SOLVERS


@dataclass
class PlannerMemo:
    first_seen_t_s: np.ndarray       # (n,) float;NaN = 尚未被窗口揭示
    owner: np.ndarray                # (n,) int32;OWNER_NONE = 未归属

    @classmethod
    def empty(cls, n_targets: int) -> "PlannerMemo":
        return cls(first_seen_t_s=np.full(int(n_targets), np.nan, dtype=FLOAT),
                   owner=np.full(int(n_targets), OWNER_NONE, dtype=np.int32))

    def mark_seen(self, j: int, t_s: float) -> None:
        if np.isnan(self.first_seen_t_s[j]):
            self.first_seen_t_s[j] = float(t_s)
```

- [ ] **Step 4: 改 `vrpsim/contracts/mission.py`**

在文件顶部 import 区加:
```python
from .planner_memo import ALL_SOLVERS
```
把
```python
    solver: str = "exact"                # "exact" | "ortools" | "greedy"
```
替换为
```python
    solver: str = "exact"                # "exact" | "ortools" | "greedy" | "nearest" | "random"
    # D28(实验3):nearest / random 是消融用的**朴素分配规则**(粘滞分配 + FIFO),
    # 不是求解器,只在 `plan_round` / `run_twophase` 的求解那一步分发。
    # 分发只按本字段的**值**,不按方法/架构身份(同 D21/D24)。
    planner_seed: int = 0                # 仅 random 读取;其余规划器忽略(D28)
```
在 `__post_init__` 第一行之前加:
```python
        if self.solver not in ALL_SOLVERS:
            raise ValueError(f"solver 必须是 {ALL_SOLVERS} 之一: {self.solver!r}")
```

- [ ] **Step 5: 跑测试确认通过**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_naive_planner.py -v`
Expected: 2 passed

- [ ] **Step 6: 在 `DECISIONS.md` 的 `## 待裁决（提交人工，未决前不许自行实现）` 行之前插入 D28**

```markdown
## D28 — 实验3 规划器消融口径(2026-09-25 人工裁决)

设计全文:`docs/superpowers/specs/2026-09-25-planner-ablation-design.md`。本条只钉契约与口径。

### 目的
量化实验2 中 ① 的优势有多少来自协作架构、多少来自局部VRP 规划器。
{① 并行, ② 逐次} × {exact, greedy, nearest, random} 析因,18 实例,random 种子 0–4。

### 契约
- `MissionConfig.solver` 取值扩为 `exact|ortools|greedy|nearest|random`;非法值 `ValueError`。
- `MissionConfig.planner_seed: int = 0`(仅 random 读);`TwoPhaseConfig` 经 `base` 代理,不另立字段。
- `contracts/planner_memo.py::PlannerMemo`:`first_seen_t_s`(首次落入 Leader 窗口的仿真时刻,逐拍,
  对所有规划器都记、纯旁路)、`owner`(粘滞归属,仅朴素规划器写)。

### 朴素规划器语义
- **粘滞**:目标首次出现在某轮池中时定 owner,之后永不改。实时调整是局部VRP 的特征,朴素规划器不享有。
- nearest:owner = 此刻离它最近的 Follower(D11 解析推算位置;等距取 id 小)。
- random:owner = blake2b(`f"{seed}:{waypoint_id}"`) mod n(不用内建 hash)。
- 每台序列 = 本轮池中本台 owner 的目标,按 `first_seen_t_s` 升序、平局按 waypoint_id 升序(FIFO)。
- 架构机制(规划周期、握手、池定义、释放回池、截断、投影、Leader 等待)一律不动。
- ② 阶段2 一次性分配,nearest 按起点 (0,0)/(0,100) ⇒ **退化为 East=50 m 切分**(二段式结构的直接推论,须写入论文;
  鲁棒性结论不得仅凭 nearest)。

### 不变性
- **硬性**:① exact 18 实例与实验2 落盘逐位相同(指纹 fixture `tests/fixtures/exp3_exact_fingerprints.json`)。
- ② exact 走挂钟预算 OR-Tools(R26 ⑦),**不设**不变性;本批次重跑,与实验2 报告的差异以脚注说明。

### 分析口径
见 spec §5:分解 A_p + P_p ≡ T;场景级用均值之比;"—" 阈值 相对 5% / 比例类 1 pp;A_p<0 不截断;
② 用 2×2 析因(架构主效应、规划器主效应、交互项);鲁棒性 = 退化比成对符号检验,仅时间/距离类指标。
```

- [ ] **Step 7: 全量回归 + 提交**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest -q`
Expected: `405 passed, 1 skipped`

```bash
git add VRPSimulation/vrpsim/contracts/planner_memo.py VRPSimulation/vrpsim/contracts/mission.py VRPSimulation/vrpsim/contracts/DECISIONS.md VRPSimulation/tests/test_naive_planner.py
git commit -m "feat(D28): 实验3 契约 —— solver 新取值、planner_seed、PlannerMemo"
```

---

### Task 3: 朴素规划器 `naive_planner.py`

**Files:**
- Create: `VRPSimulation/vrpsim/naive_planner.py`
- Test: `VRPSimulation/tests/test_naive_planner.py`(追加)

**Interfaces:**
- Consumes: `PlannerMemo`, `OWNER_NONE`, `NAIVE_SOLVERS`(Task 2)
- Produces:
  - `stable_owner(seed: int, waypoint_id: int, n_vehicles: int) -> int`
  - `plan_naive(solver: str, starts_ned: Sequence[np.ndarray], pool: np.ndarray, targets_ned: np.ndarray, waypoint_ids: np.ndarray, memo: PlannerMemo, seed: int) -> List[List[int]]`
    —— 返回形状与 `solve_minmax_vrp_from` 的 `routes` **一致**:`routes[i]` 是 **pool 内位置** 的序列(即 `pool[k]` 的 k)。副作用:给 pool 中 `owner==OWNER_NONE` 者写 owner。

- [ ] **Step 1: 写失败测试,追加到 `tests/test_naive_planner.py`**

```python
import os
import subprocess
import sys

from vrpsim.naive_planner import plan_naive, stable_owner

_STARTS = [np.array([0.0, 0.0]), np.array([0.0, 100.0])]


def _memo(first_seen):
    m = PlannerMemo.empty(len(first_seen))
    m.first_seen_t_s[:] = first_seen
    return m


def test_nearest_assigns_by_distance_and_is_sticky():
    tg = np.array([[10.0, 10.0], [10.0, 90.0]])
    wp = np.array([1, 2])
    m = _memo([1.0, 2.0])
    r = plan_naive("nearest", _STARTS, np.array([0, 1]), tg, wp, m, 0)
    assert r == [[0], [1]]
    assert list(m.owner) == [0, 1]
    # 两台都挪到对面:无记忆的话会换人;粘滞 ⇒ 不变
    r2 = plan_naive("nearest", _STARTS[::-1], np.array([0, 1]), tg, wp, m, 0)
    assert list(m.owner) == [0, 1] and r2 == [[0], [1]]


def test_nearest_equidistant_picks_lower_id():
    m = _memo([1.0])
    plan_naive("nearest", _STARTS, np.array([0]), np.array([[5.0, 50.0]]),
               np.array([7]), m, 0)
    assert m.owner[0] == 0


def test_fifo_tie_broken_by_waypoint_id():
    """pool 下标顺序 ≠ waypoint_id 顺序(合成场景就是这样);同拍揭示时按 id。"""
    tg = np.array([[10.0, 10.0], [11.0, 10.0], [12.0, 10.0]])
    wp = np.array([30, 5, 17])
    m = _memo([4.0, 4.0, 3.0])
    r = plan_naive("nearest", _STARTS, np.array([0, 1, 2]), tg, wp, m, 0)
    assert r[0] == [2, 1, 0]          # t=3 的先;t=4 两个按 id 5 < 30


def test_fifo_nan_first_seen_goes_last():
    tg = np.array([[10.0, 10.0], [11.0, 10.0]])
    m = _memo([np.nan, 8.0])
    r = plan_naive("nearest", _STARTS, np.array([0, 1]), tg, np.array([1, 2]), m, 0)
    assert r[0] == [1, 0]


def test_routes_index_pool_positions_not_target_indices():
    tg = np.array([[10.0, 10.0]] * 5)
    m = _memo([0.0] * 5)
    r = plan_naive("nearest", _STARTS, np.array([3, 4]), tg, np.arange(1, 6), m, 0)
    assert sorted(r[0] + r[1]) == [0, 1]              # pool 内位置
    assert m.owner[3] == 0 and m.owner[4] == 0 and m.owner[0] == OWNER_NONE


def test_random_owner_depends_only_on_seed_and_waypoint_id():
    ids = np.arange(1, 45)
    a = [stable_owner(3, int(w), 2) for w in ids]
    assert a == [stable_owner(3, int(w), 2) for w in ids]
    assert set(a) == {0, 1}
    per_seed = [tuple(stable_owner(s, int(w), 2) for w in ids) for s in range(5)]
    assert len(set(per_seed)) == 5                     # 5 个种子归属不全相同
    m = _memo([0.0] * 44)
    plan_naive("random", _STARTS, np.arange(44), np.zeros((44, 2)), ids, m, 3)
    assert list(m.owner) == a


def test_random_owner_independent_of_pythonhashseed():
    code = ("from vrpsim.naive_planner import stable_owner;"
            "print([stable_owner(2, w, 2) for w in range(1, 30)])")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    outs = []
    for hs in ("0", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hs,
                   PYTHONPATH=os.pathsep.join([root, os.path.dirname(root)]))
        outs.append(subprocess.run([sys.executable, "-c", code], env=env, cwd=root,
                                   capture_output=True, text=True, check=True).stdout)
    assert outs[0] == outs[1]


def test_plan_naive_rejects_non_naive_solver():
    with pytest.raises(ValueError):
        plan_naive("exact", _STARTS, np.array([0]), np.zeros((1, 2)), np.array([1]),
                   _memo([0.0]), 0)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_naive_planner.py -v`
Expected: FAIL,`ModuleNotFoundError: vrpsim.naive_planner`

- [ ] **Step 3: 实现 `vrpsim/naive_planner.py`**

```python
"""[实验3 / D28] 朴素规划器:粘滞分配 + FIFO。

与 `planner.solve_minmax_vrp_from` 同一返回形状(routes[i] = pool 内位置序列),
故 `plan_round` 的截断/投影/Assignment 组装一行不用改。

语义(D28):
  owner 一经写入永不改 —— 实时调整是局部VRP 的特征,朴素规划器不享有;
  每台序列按 first_seen_t_s 升序(NaN 视为 +∞,排最后),平局按 waypoint_id 升序。
"""
from __future__ import annotations

import hashlib
import math
from typing import List, Sequence

import numpy as np

from .contracts.planner_memo import NAIVE_SOLVERS, OWNER_NONE, PlannerMemo

__all__ = ["stable_owner", "plan_naive"]


def stable_owner(seed: int, waypoint_id: int, n_vehicles: int) -> int:
    """random 的归属:只由 (seed, waypoint_id) 决定。

    ⚠ 不用内建 hash —— 它受 PYTHONHASHSEED 影响,跨进程不可复现。
    """
    h = hashlib.blake2b(f"{int(seed)}:{int(waypoint_id)}".encode("ascii"), digest_size=8)
    return int.from_bytes(h.digest(), "little") % int(n_vehicles)


def _assign_owners(solver: str, starts: Sequence[np.ndarray], pool: np.ndarray,
                   targets_ned: np.ndarray, waypoint_ids: np.ndarray,
                   memo: PlannerMemo, seed: int) -> None:
    n = len(starts)
    for j in pool:
        j = int(j)
        if memo.owner[j] != OWNER_NONE:
            continue                                  # 粘滞:已归属者不重判
        if solver == "nearest":
            p = np.asarray(targets_ned[j], dtype=float).reshape(2)
            d = [float(np.hypot(*(p - np.asarray(s, dtype=float).reshape(2))))
                 for s in starts]
            memo.owner[j] = int(np.argmin(d))         # argmin 取首个最小 ⇒ 等距取 id 小
        else:
            memo.owner[j] = stable_owner(seed, int(waypoint_ids[j]), n)


def plan_naive(solver: str, starts_ned: Sequence[np.ndarray], pool: np.ndarray,
               targets_ned: np.ndarray, waypoint_ids: np.ndarray,
               memo: PlannerMemo, seed: int) -> List[List[int]]:
    if solver not in NAIVE_SOLVERS:
        raise ValueError(f"plan_naive 只接受 {NAIVE_SOLVERS}: {solver!r}")
    pool = np.asarray(pool, dtype=int).reshape(-1)
    _assign_owners(solver, starts_ned, pool, targets_ned, waypoint_ids, memo, seed)

    def key(k: int):
        fs = float(memo.first_seen_t_s[int(pool[k])])
        return (math.inf if math.isnan(fs) else fs, int(waypoint_ids[int(pool[k])]))

    routes: List[List[int]] = [[] for _ in starts_ned]
    for k in sorted(range(pool.size), key=key):
        routes[int(memo.owner[int(pool[k])])].append(k)
    return routes
```

- [ ] **Step 4: 跑测试确认通过**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_naive_planner.py -v`
Expected: 10 passed

- [ ] **Step 5: 全量回归 + 提交**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest -q`
Expected: `413 passed, 1 skipped`

```bash
git add VRPSimulation/vrpsim/naive_planner.py VRPSimulation/tests/test_naive_planner.py
git commit -m "feat(D28): 朴素规划器 nearest/random —— 粘滞分配 + FIFO"
```

---

### Task 4: 接入 ① —— `plan_round(memo=...)` 分发 + 任务循环逐拍记 `first_seen_t_s`

**Files:**
- Modify: `VRPSimulation/vrpsim/planner.py`(`plan_round`,约 423–495 行)
- Modify: `VRPSimulation/vrpsim/mission.py`(`MissionResult` 字段、`run_mission` 主循环约 582–660 行、结果组装约 790 行、`save_result` 约 912 行)
- Test: `VRPSimulation/tests/test_naive_planner.py`(追加)

**Interfaces:**
- Consumes: `plan_naive`(Task 3)、`PlannerMemo`/`NAIVE_SOLVERS`(Task 2)
- Produces:
  - `plan_round(..., world_north_max_m=None, memo: Optional[PlannerMemo] = None)`;`cfg.solver ∈ NAIVE_SOLVERS and memo is None` ⇒ `ValueError`
  - `MissionResult.first_seen_t_s: np.ndarray`、`MissionResult.planner_owner: np.ndarray`(默认空数组)
  - `save_result` 新增 npz 键 `first_seen_t_s`、`planner_owner`(**不**改 meta)

- [ ] **Step 1: 写失败测试,追加到 `tests/test_naive_planner.py`**

```python
from msim.geometry.window import window_contains_world

from vrpsim.contracts.config import mothra_window_config
from vrpsim.mission import run_mission
from vrpsim.planner import plan_round
from vrpsim.world import build_mothra_world


@pytest.fixture(scope="module")
def mw():
    return build_mothra_world()


@pytest.fixture(scope="module")
def naive_runs(mw):
    return {s: run_mission(MissionConfig(solver=s, max_mission_time_s=40000.0), mw)
            for s in ("nearest", "random")}


def test_plan_round_naive_requires_memo(mw):
    cfg = MissionConfig(solver="nearest")
    with pytest.raises(ValueError):
        plan_round(t_plan_s=0.0, t_deliver_s=0.0, follower_positions=_STARTS,
                   targets_ned=mw.dataset.targets_ned, waypoint_ids=mw.dataset.waypoint_id,
                   region=None, visited=[False] * mw.dataset.n,
                   occupied=[-1] * mw.dataset.n, world_east_max_m=100.0, cfg=cfg)


@pytest.mark.parametrize("solver", ["nearest", "random"])
def test_mission_naive_completes_and_records_solver(naive_runs, solver):
    r = naive_runs[solver]
    assert r.coverage == 1.0 and not r.meta["timed_out"]
    used = {pr.solver for pr in r.plan_rounds} - {"trivial"}
    assert used == {solver}
    assert {a.solver for a in r.assignments if a.n_real} == {solver}


@pytest.mark.parametrize("solver", ["nearest", "random"])
def test_mission_owner_sticky_across_rounds(naive_runs, solver):
    """每个 waypoint 在所有 Assignment 里只出现在同一台名下(跨截断与释放回池)。"""
    r = naive_runs[solver]
    seen = {}
    for a in r.assignments:
        for w in a.wp_ids:
            assert seen.setdefault(w, a.follower_id) == a.follower_id, (w, seen[w], a.follower_id)
    id_to_idx = {int(w): j for j, w in enumerate(r.waypoint_ids)}
    for w, f in seen.items():
        assert r.planner_owner[id_to_idx[w]] == f
        assert r.visit_by[id_to_idx[w]] == f


def test_mission_random_owner_matches_stable_hash(naive_runs):
    r = naive_runs["random"]
    for j, w in enumerate(r.waypoint_ids):
        assert r.planner_owner[j] == stable_owner(0, int(w), 2)


def test_mission_fifo_order_within_assignment(naive_runs):
    r = naive_runs["nearest"]
    id_to_idx = {int(w): j for j, w in enumerate(r.waypoint_ids)}
    for a in r.assignments:
        keys = [(r.first_seen_t_s[id_to_idx[w]], w) for w in a.wp_ids]
        assert keys == sorted(keys)


def test_first_seen_is_first_tick_inside_leader_window(naive_runs, mw):
    """spec §8.2-8:first_seen_t_s = 目标首次落入 Leader 窗口的时刻(用落盘的 Leader 位姿重建窗口)。"""
    from msim.geometry.window import get_window

    r = naive_runs["nearest"]
    cfg = MissionConfig()
    wc = mothra_window_config(look_back_m=cfg.window_look_back_m, width_m=cfg.window_width_m)
    first = np.full(mw.dataset.n, np.nan)
    for k, t in enumerate(r.t_s):
        # Pose = [x_N, y_E, psi](msim/contracts/types);同 viz.sweep_times 的重建口径
        reg = get_window(np.array([r.leader_north_m[k], r.leader_east_m[k],
                                   r.leader_psi[k]], dtype=float), wc)
        for j in np.flatnonzero(np.isnan(first)):
            if window_contains_world(reg, mw.dataset.targets_ned[j]):
                first[j] = t
    np.testing.assert_array_equal(first, r.first_seen_t_s)


def test_exact_path_untouched_by_memo_and_seed(mw):
    """exact 下 planner_seed 被忽略:两个种子逐位相同。"""
    a = run_mission(MissionConfig(planner_seed=0), mw)
    b = run_mission(MissionConfig(planner_seed=4), mw)
    np.testing.assert_array_equal(a.visit_time_s, b.visit_time_s)
    np.testing.assert_array_equal(a.follower_pos, b.follower_pos)
    assert (a.planner_owner == OWNER_NONE).all()
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_naive_planner.py -v`
Expected: 新增 9 条 FAIL —— `test_plan_round_naive_requires_memo` 抛的是 `AttributeError`(region=None)而非 `ValueError`;其余因 `MissionResult` 无 `planner_owner` / `first_seen_t_s` 而失败。Task 2/3 的 10 条仍 PASS。

- [ ] **Step 3: 改 `vrpsim/planner.py`**

import 区加:
```python
from .contracts.planner_memo import NAIVE_SOLVERS, PlannerMemo
from .naive_planner import plan_naive
```
`plan_round` 签名末尾加 `memo: Optional[PlannerMemo] = None`,docstring 末尾追加一段:
```
    `memo`(D28,实验3):仅 `cfg.solver ∈ {nearest, random}` 时使用 —— 粘滞归属 + FIFO,
    见 `naive_planner.py`。exact / ortools / greedy 完全不读它,代码路径与改动前一致。
```
函数体第一行(`starts = ...` 之前)加:
```python
    naive = cfg.solver in NAIVE_SOLVERS
    if naive and memo is None:
        raise ValueError(f"solver={cfg.solver!r} 需要 PlannerMemo(D28),不静默退化")
```
把原求解块
```python
        routes, solver_used = solve_minmax_vrp_from(
            starts, [targets_ned[j] for j in pool],
            ...
            solver=cfg.solver)
```
包成:
```python
        if naive:
            routes = plan_naive(cfg.solver, starts, pool, targets_ned, waypoint_ids,
                                memo, cfg.planner_seed)
            solver_used = cfg.solver
        else:
            routes, solver_used = solve_minmax_vrp_from(
                starts, [targets_ned[j] for j in pool],
                time_limit_s=cfg.vrp_time_limit_s,
                span_coefficient=cfg.vrp_span_coefficient,
                exact_max_targets=cfg.vrp_exact_max_targets,
                gls_lambda=cfg.vrp_gls_lambda,
                solver=cfg.solver)
```
(else 分支内参数逐字照原样,只缩进。)

- [ ] **Step 4: 改 `vrpsim/mission.py`**

import 区加:
```python
from .contracts.planner_memo import OWNER_NONE, PlannerMemo
```
`MissionResult` 在 `meta` 字段**之前**加:
```python
    # --- 实验3(D28)-----------------------------------------------------
    # 首次落入 Leader 窗口的时刻(逐拍,所有规划器都记,纯旁路)与朴素规划器的粘滞归属。
    first_seen_t_s: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=FLOAT))
    planner_owner: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int32))
```
`run_mission` 中 `tracker = LeaderTracker(cfg)` 之后加:
```python
    memo = PlannerMemo.empty(n_t)                      # D28:粘滞记忆,本循环独占
```
主循环 `region = leader.window(win_cfg)` 之后紧接着加:
```python
        # D28:逐拍记"首次落入窗口"时刻。纯旁路 —— 不读、不改任何既有状态。
        for j in np.flatnonzero(np.isnan(memo.first_seen_t_s)):
            if window_contains_world(region, ds.targets_ned[j]):
                memo.mark_seen(int(j), t)
```
`plan_round(` 调用加一个关键字 `memo=memo,`(放在 `world_north_max_m=...` 之后)。
`MissionResult(` 组装处在 `meta=` 之前加:
```python
        first_seen_t_s=memo.first_seen_t_s.copy(),
        planner_owner=memo.owner.copy(),
```
`save_result` 的 `np.savez(` 调用在 `meta_json=` 之前加:
```python
             first_seen_t_s=res.first_seen_t_s, planner_owner=res.planner_owner,
```

- [ ] **Step 5: 跑测试确认通过**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_naive_planner.py -v`
Expected: 19 passed

- [ ] **Step 6: 加 ① exact 指纹回归测试,追加到 `tests/test_planner_ablation.py`**

```python
_DATA_OK = os.path.isdir(os.path.join(os.path.dirname(ablation.FINGERPRINT_FIXTURE),
                                      "..", "..", "data", "scenarios", "synth", "S5b"))


@pytest.mark.skipif(not _DATA_OK, reason="data/ 未落盘(.gitignore)")
@pytest.mark.parametrize("spec_id,leaf", [("S5b", "S5b_seed0"), ("S0", "S0_seed0")])
def test_exact_bitwise_matches_experiment_2(tmp_path, spec_id, leaf):
    """spec §6.1 硬性:① exact 与实验2 落盘逐位相同(18 实例全量在脚本 21 里验)。"""
    from vrpsim.contracts.mission import MissionConfig
    from vrpsim.mission import run_mission, save_result

    with open(ablation.FINGERPRINT_FIXTURE, encoding="utf-8") as f:
        base = json.load(f)[leaf]
    res = run_mission(MissionConfig(max_mission_time_s=40000.0),
                      ablation.load_instance_world(spec_id, 0))
    p = str(tmp_path / "mission.npz")
    save_result(res, p)
    assert ablation.compare_fingerprints(base, ablation.mission_fingerprint(p)) == []
```

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_planner_ablation.py -v`
Expected: 5 passed

- [ ] **Step 7: 全量回归 + 提交**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest -q`
Expected: `424 passed, 1 skipped`

```bash
git add VRPSimulation/vrpsim/planner.py VRPSimulation/vrpsim/mission.py VRPSimulation/tests/test_naive_planner.py VRPSimulation/tests/test_planner_ablation.py
git commit -m "feat(D28): ① 局部VRP 接入朴素规划器;exact 逐位不变"
```

---

### Task 5: 接入 ② —— 阶段1 逐拍记 `first_seen_t_s`,阶段2 分发

**Files:**
- Modify: `VRPSimulation/vrpsim/twophase.py`(`TwoPhaseResult` 字段;`run_twophase` 约 213–300 行;`save_twophase_result`)
- Test: `VRPSimulation/tests/test_naive_planner.py`(追加)

**Interfaces:**
- Consumes: `plan_naive`、`PlannerMemo`、`NAIVE_SOLVERS`
- Produces: `TwoPhaseResult.first_seen_t_s`、`TwoPhaseResult.planner_owner`(默认空数组);npz 新增同名键;`meta["solver"]` 对朴素规划器记 `nearest`/`random`

- [ ] **Step 1: 写失败测试,追加到 `tests/test_naive_planner.py`**

```python
from vrpsim.contracts.twophase import TwoPhaseConfig
from vrpsim.twophase import run_twophase


@pytest.fixture(scope="module")
def twophase_runs(mw):
    return {s: run_twophase(TwoPhaseConfig(base=MissionConfig(solver=s,
                                                              max_mission_time_s=40000.0)), mw)
            for s in ("nearest", "random")}


def test_twophase_nearest_is_east_split(twophase_runs, mw):
    """spec §2.1:起点 (0,0)/(0,100) ⇒ nearest 退化为 East=50 m 一刀切。钉住,防误读为 bug。"""
    r = twophase_runs["nearest"]
    east = mw.dataset.targets_ned[:, 1]
    assert np.all(r.planner_owner[east < 50.0] == 0)
    assert np.all(r.planner_owner[east > 50.0] == 1)


@pytest.mark.parametrize("solver", ["nearest", "random"])
def test_twophase_naive_assigns_every_target(twophase_runs, solver):
    r = twophase_runs[solver]
    assert sorted(j for route in r.routes for j in route) == list(range(r.n_targets))
    assert r.coverage == 1.0 and not r.meta["timed_out"]
    assert r.meta["solver"] == solver and r.n_vrp_solves == 1


def test_twophase_routes_are_fifo(twophase_runs):
    r = twophase_runs["random"]
    for route in r.routes:
        keys = [(r.first_seen_t_s[j], int(r.waypoint_ids[j])) for j in route]
        assert keys == sorted(keys)


def test_twophase_first_seen_all_in_phase1(twophase_runs):
    r = twophase_runs["nearest"]
    assert np.isfinite(r.first_seen_t_s).all()
    assert r.first_seen_t_s.max() <= r.t_survey_s + 1e-9


def test_twophase_random_owner_matches_stable_hash(twophase_runs):
    r = twophase_runs["random"]
    for j, w in enumerate(r.waypoint_ids):
        assert r.planner_owner[j] == stable_owner(0, int(w), 2)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_naive_planner.py -k twophase -v`
Expected: FAIL(`TwoPhaseResult` 无 `planner_owner`)

- [ ] **Step 3: 改 `vrpsim/twophase.py`**

import 区加:
```python
from msim.geometry.window import window_contains_world

from .contracts.config import mothra_window_config
from .contracts.planner_memo import NAIVE_SOLVERS, PlannerMemo
from .naive_planner import plan_naive
```
`TwoPhaseResult` 在 `meta` 字段之前加:
```python
    # 实验3(D28):阶段1 首次落入 Leader 窗口的时刻、朴素规划器的归属
    first_seen_t_s: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=FLOAT))
    planner_owner: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
```
`run_twophase` 中,把"阶段2 的全局 VRP"整块(从 `starts = [...]` 到 `n_vrp_solves = 1`)改为:
```python
    starts = [np.asarray(s, dtype=FLOAT).reshape(2) for s in cfg.vehicle_starts_ned]
    memo = PlannerMemo.empty(n_t)
    win_cfg = mothra_window_config(look_back_m=base.window_look_back_m,
                                   width_m=base.window_width_m)
    naive = base.solver in NAIVE_SOLVERS
    if naive:
        # D28:朴素规划器要按"发现顺序"排,必须等阶段1 走完才分配(见主循环)。
        #   仍然只分配一次,与二段式定义一致。
        routes = None
        solver_used = base.solver
        solve_wall_s = 0.0
    else:
        _t0 = time.perf_counter()
        # (原注释与 solve_minmax_vrp_from 调用逐字保留)
        routes, solver_used = solve_minmax_vrp_from(
            starts, list(ds.targets_ned),
            time_limit_s=cfg.vrp_time_limit_s,
            span_coefficient=base.vrp_span_coefficient,
            exact_max_targets=base.vrp_exact_max_targets,
            gls_lambda=base.vrp_gls_lambda,
            solver=cfg.solver)
        solve_wall_s = time.perf_counter() - _t0
    n_vrp_solves = 1
```
主循环 `while` 体开头、`if not dispatched and leader.finished:` **之前**加:
```python
        # D28:阶段1 逐拍记"首次落入窗口"时刻(与 ① 同一定义)。纯旁路。
        if not dispatched:
            region = leader.window(win_cfg)
            for j in np.flatnonzero(np.isnan(memo.first_seen_t_s)):
                if window_contains_world(region, ds.targets_ned[j]):
                    memo.mark_seen(int(j), t)
```
`if not dispatched and leader.finished:` 块内、`for i, r in enumerate(routes):` 之前加:
```python
            if naive:
                # 全局目标表 = 全部目标(与 exact 分支同一输入);从未被揭示者 FIFO 排最后。
                routes = plan_naive(base.solver, starts, np.arange(n_t), ds.targets_ned,
                                    ds.waypoint_id, memo, base.planner_seed)
```
`if not dispatched: timed_out = True` 之后加一行(防 Leader 未走完时 routes 为 None):
```python
    if routes is None:
        routes = [[] for _ in starts]
```
`TwoPhaseResult(` 组装处 `meta=` 之前加:
```python
        first_seen_t_s=memo.first_seen_t_s.copy(),
        planner_owner=memo.owner.copy(),
```
`save_twophase_result` 的 `np.savez(` 在 `meta_json=` 之前加:
```python
             first_seen_t_s=res.first_seen_t_s, planner_owner=res.planner_owner,
```

- [ ] **Step 4: 跑测试确认通过**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_naive_planner.py tests/test_twophase.py -v`
Expected: 全部 passed(`test_naive_planner.py` 共 25 条)

- [ ] **Step 5: 全量回归 + 提交**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest -q`
Expected: `430 passed, 1 skipped`

```bash
git add VRPSimulation/vrpsim/twophase.py VRPSimulation/tests/test_naive_planner.py
git commit -m "feat(D28): ② 二段式接入朴素规划器(阶段1 记发现顺序,阶段2 一次分配)"
```

---

### Task 6: 批跑脚本 `21_run_planner_ablation.py`(含 18 实例 exact 逐位验收)

**Files:**
- Create: `VRPSimulation/scripts/21_run_planner_ablation.py`
- Test: `VRPSimulation/tests/test_planner_ablation.py`(追加)

**Interfaces:**
- Consumes: `ablation.INSTANCES / load_instance_world / mission_fingerprint / compare_fingerprints / FINGERPRINT_FIXTURE`、`run_mission`、`run_twophase`、`write_metric_csv`
- Produces:
  - `ablation.RUN_GRID(planners, seeds) -> List[Tuple[str, str, int]]` —— `(arch, planner, planner_seed)`;arch ∈ `("vrp", "twophase")`;random 展开 5 种子,其余 seed=0
  - 落盘:`data/ablation/<leaf>/<arch>_<planner>[_s<k>].npz`、`logs/ablation/<leaf>/ablation.csv`(lead 列 `run_id, arch, planner, planner_seed, scenario`)、`logs/ablation/exact_invariance.md`
  - 退出码:exact 指纹有任何不一致 ⇒ 1

- [ ] **Step 1: 写失败测试,追加到 `tests/test_planner_ablation.py`**

```python
def test_run_grid_counts():
    g = ablation.run_grid(("exact", "greedy", "nearest", "random"), (0, 1, 2, 3, 4))
    assert len(g) == 16                          # 每架构 3 + 5
    assert len(g) * len(ablation.INSTANCES) == 288
    assert ("vrp", "random", 4) in g and ("twophase", "exact", 0) in g
    assert all(s == 0 for _, p, s in g if p != "random")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_planner_ablation.py::test_run_grid_counts -v`
Expected: FAIL,`AttributeError: module 'vrpsim.ablation' has no attribute 'run_grid'`

- [ ] **Step 3: 在 `vrpsim/ablation.py` 追加 `run_grid`**

```python
ARCHS = ("vrp", "twophase")
PLANNERS = ("exact", "greedy", "nearest", "random")
RANDOM_SEEDS = (0, 1, 2, 3, 4)


def run_grid(planners=PLANNERS, seeds=RANDOM_SEEDS) -> List[Tuple[str, str, int]]:
    """(arch, planner, planner_seed)。只有 random 展开种子;其余种子恒 0(规划器不读它)。"""
    out: List[Tuple[str, str, int]] = []
    for arch in ARCHS:
        for p in planners:
            for s in (seeds if p == "random" else (0,)):
                out.append((arch, p, int(s)))
    return out


def run_id(arch: str, planner: str, seed: int) -> str:
    return f"{arch}_{planner}" + (f"_s{seed}" if planner == "random" else "")
```

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_planner_ablation.py -v`
Expected: 6 passed

- [ ] **Step 4: 写 `scripts/21_run_planner_ablation.py`**

```python
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""21 — 実験3 规划器消融批跑(D28)。

{vrp, twophase} × {exact, greedy, nearest, random(种子 0-4)} × 18 实例 = 288 次。
其余配置沿用 17_compare_arms.py(MissionConfig(max_mission_time_s=40000))。
③ lawnmower / ④ adaptive 不在此跑 —— 22 直接读 logs/arms/ 的实验2 结果。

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
    return ap


def main() -> int:
    args = build_parser().parse_args()
    with open(ablation.FINGERPRINT_FIXTURE, encoding="utf-8") as f:
        fixture = json.load(f)
    inv: List[str] = []
    bad = 0
    for spec_id, seed, leaf in ablation.INSTANCES:
        if args.only and leaf not in args.only:
            continue
        mw = ablation.load_instance_world(spec_id, seed)
        data_dir = os.path.join(DEFAULT_DATA_DIR, "ablation", leaf)
        rows: List[Dict[str, Any]] = []
        for arch, planner, pseed in ablation.run_grid():
            rid = ablation.run_id(arch, planner, pseed)
            base = MissionConfig(max_mission_time_s=args.max_time, solver=planner,
                                 planner_seed=pseed)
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
            if arch == "vrp" and planner == "exact":
                diff = ablation.compare_fingerprints(fixture[leaf],
                                                     ablation.mission_fingerprint(p))
                inv.append(f"| `{leaf}` | {'✓ 逐位一致' if not diff else '✗ ' + ', '.join(diff)} |")
                bad += bool(diff)
        write_metric_csv(rows, os.path.join(LOGS_DIR, "ablation", leaf, "ablation.csv"),
                         lead_cols=("run_id", "arch", "planner", "planner_seed", "scenario"),
                         scenarios=(SCENARIO_VRP, SCENARIO_TWOPHASE))
    out = os.path.join(LOGS_DIR, "ablation", "exact_invariance.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# ① exact 逐位不变性(spec §6.1,硬性)\n\n| 实例 | 结果 |\n|---|---|\n")
        f.write("\n".join(inv) + "\n")
    print(f"\nexact 不变性:{len(inv) - bad}/{len(inv)} 一致 → {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: 冒烟 —— 只跑最小实例**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/21_run_planner_ablation.py --only S5b_seed0`
Expected: 16 行运行记录,全部 `観測 6/6`、`timed_out=False`;末行 `exact 不变性:1/1 一致`;退出码 0。

- [ ] **Step 6: 全量回归 + 提交**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest -q`
Expected: `431 passed, 1 skipped`

```bash
git add VRPSimulation/vrpsim/ablation.py VRPSimulation/scripts/21_run_planner_ablation.py VRPSimulation/tests/test_planner_ablation.py
git commit -m "feat(exp3): 21 批跑脚本 —— 288 次 + 18 实例 exact 逐位验收"
```

---

### Task 7: 分析口径纯函数 + 汇总脚本 `22_summarise_planner_ablation.py`

**Files:**
- Modify: `VRPSimulation/vrpsim/ablation.py`(追加分析函数)
- Create: `VRPSimulation/scripts/22_summarise_planner_ablation.py`
- Test: `VRPSimulation/tests/test_planner_ablation.py`(追加)

**Interfaces:**
- Produces(`ablation.py`):
  - `METRICS = ("t_per_target_s", "t_complete_s", "fleet_distance_m", "max_distance_m", "load_imbalance_time_frac")`;`FRACTION_METRICS = ("load_imbalance_time_frac",)`;`ROBUSTNESS_METRICS = METRICS[:4]`
  - `Decomp(total, arch, planner, share)`(frozen dataclass;`share: Optional[float]`)
  - `decompose(m_x, m_exact, m_p, *, fraction: bool) -> Decomp`
  - `factorial(m1_exact, m1_p, m2_exact, m2_p) -> Dict[str, float]` 键 `arch_main, planner_main, interaction`
  - `sign_test(d1: Sequence[float], d2: Sequence[float], tol=1e-9) -> Dict[str, float]` 键 `wins, losses, ties, p_value`(wins = d1 < d2)

- [ ] **Step 1: 写失败测试,追加到 `tests/test_planner_ablation.py`**

```python
def test_decompose_identity_and_share():
    d = ablation.decompose(100.0, 40.0, 70.0, fraction=False)
    assert (d.total, d.arch, d.planner) == (60.0, 30.0, 30.0)
    assert d.arch + d.planner == d.total and d.share == 0.5


def test_decompose_threshold_relative_5pct():
    assert ablation.decompose(41.9, 40.0, 41.0, fraction=False).share is None   # |T|=1.9 < 2.0
    assert ablation.decompose(42.1, 40.0, 41.0, fraction=False).share is not None


def test_decompose_threshold_fraction_1pp():
    assert ablation.decompose(0.015, 0.006, 0.01, fraction=True).share is None  # 0.9 pp
    assert ablation.decompose(0.020, 0.006, 0.01, fraction=True).share is not None


def test_decompose_negative_arch_not_clipped():
    d = ablation.decompose(50.0, 40.0, 60.0, fraction=False)
    assert d.arch == -10.0 and d.share == 2.0


def test_factorial_hand_example():
    f = ablation.factorial(m1_exact=30.0, m1_p=36.0, m2_exact=50.0, m2_p=70.0)
    assert f == {"arch_main": 0.5 * (20.0 + 34.0),
                 "planner_main": 0.5 * (6.0 + 20.0),
                 "interaction": 20.0 - 6.0}


def test_sign_test_known_case():
    r = ablation.sign_test([1.0] * 9 + [2.0, 5.0], [2.0] * 9 + [1.0, 5.0])
    assert (r["wins"], r["losses"], r["ties"]) == (9, 1, 1)
    assert abs(r["p_value"] - 0.021484375) < 1e-12       # 双侧 binom(9;10,0.5)
    assert ablation.sign_test([1.0], [1.0])["p_value"] == 1.0
```

- [ ] **Step 2: 跑测试确认失败**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_planner_ablation.py -v`
Expected: FAIL,`AttributeError: ... 'decompose'`

- [ ] **Step 3: 在 `vrpsim/ablation.py` 追加分析函数**

```python
from dataclasses import dataclass
from typing import Optional, Sequence

METRICS = ("t_per_target_s", "t_complete_s", "fleet_distance_m", "max_distance_m",
           "load_imbalance_time_frac")
FRACTION_METRICS = ("load_imbalance_time_frac",)
# 比例类指标分母可能近 0 ⇒ 不算退化比(spec §5.4)
ROBUSTNESS_METRICS = tuple(m for m in METRICS if m not in FRACTION_METRICS)

REL_THRESHOLD = 0.05        # 时间/距离类:|T| < 5% × |m(①,exact)| ⇒ 占比 "—"
ABS_THRESHOLD_FRAC = 0.01   # 比例类:|T| < 1 个百分点 ⇒ 占比 "—"


@dataclass(frozen=True)
class Decomp:
    total: float       # T   = m(X) − m(①,exact)
    arch: float        # A_p = m(X) − m(①,p)
    planner: float     # P_p = m(①,p) − m(①,exact)
    share: Optional[float]   # P_p / T;|T| 过小时 None(表中 "—");不截断


def decompose(m_x: float, m_exact: float, m_p: float, *, fraction: bool) -> Decomp:
    """spec §5.2。全部指标越小越好。A_p < 0 照实返回(占比 > 100%)。"""
    t = m_x - m_exact
    a = m_x - m_p
    p = m_p - m_exact
    thr = ABS_THRESHOLD_FRAC if fraction else REL_THRESHOLD * abs(m_exact)
    return Decomp(total=t, arch=a, planner=p, share=None if abs(t) < thr else p / t)


def factorial(m1_exact: float, m1_p: float, m2_exact: float, m2_p: float) -> Dict[str, float]:
    """spec §5.3 的 2×2 析因。交互项 > 0 ⇔ 换朴素规划器后 ② 掉得比 ① 多。"""
    return {"arch_main": 0.5 * ((m2_exact - m1_exact) + (m2_p - m1_p)),
            "planner_main": 0.5 * ((m1_p - m1_exact) + (m2_p - m2_exact)),
            "interaction": (m2_p - m2_exact) - (m1_p - m1_exact)}


def sign_test(d1: Sequence[float], d2: Sequence[float], tol: float = 1e-9) -> Dict[str, float]:
    """成对符号检验(spec §5.4)。wins = d1 < d2(① 退化更小);平局不参与检验。"""
    from scipy.stats import binomtest

    wins = sum(1 for a, b in zip(d1, d2) if a < b - tol)
    losses = sum(1 for a, b in zip(d1, d2) if a > b + tol)
    ties = len(d1) - wins - losses
    n = wins + losses
    p = 1.0 if n == 0 else float(binomtest(wins, n, 0.5, alternative="two-sided").pvalue)
    return {"wins": wins, "losses": losses, "ties": ties, "p_value": p}
```

(`Dict`、`List`、`Tuple` 已在文件顶部导入;把 `Optional, Sequence` 并入顶部 `typing` 导入,`dataclass` 并入顶部。)

- [ ] **Step 4: 跑测试确认通过**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_planner_ablation.py -v`
Expected: 12 passed

- [ ] **Step 5: 写 `scripts/22_summarise_planner_ablation.py`**

```python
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
    ok[leaf][(arch, planner)] = 全部种子都全覆盖且未超时;base[leaf][arm] = {metric: value}"""
    cells, ok, base = {}, {}, {}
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
    return cells, ok, base


def _scen(leaf: str) -> str:
    return leaf.split("_seed")[0]


def _fmt(v: Optional[float], frac: bool) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:+.2%}" if frac else f"{v:+.1f}"


def main() -> None:
    cells, ok, base = load_cells()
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
    for m in ablation.METRICS:
        frac = m in ablation.FRACTION_METRICS
        out.append(f"## ① 分解 `{m}`(规划器占比 = P_p/T;场景级均值之比)\n")
        out.append("| 场景 | 基线 | T | " + " | ".join(f"A/P/占比 ({p})" for p in NAIVE) + " |")
        out.append("|---|---|---|" + "---|" * len(NAIVE))
        for s in SCEN_ORDER:
            for arm, label in BASELINES:
                if frac and arm == "adaptive_n3":
                    out.append(f"| {s} | {label} | — | " + " | ".join("—" for _ in NAIVE)
                               + " |  (D27:均衡族不适用于 adaptive)")
                    continue
                cols = []
                t_str = "—"
                for p in NAIVE:
                    leaves = [l for l in by_scen[s]
                              if ok[l][("vrp", p)] and ok[l][("vrp", "exact")]]
                    if not leaves:
                        cols.append("⚠ 无健康实例")
                        continue
                    d = ablation.decompose(mean(leaves, lambda l: base[l][arm][m]),
                                           mean(leaves, lambda l: cells[l][("vrp", "exact")][m]),
                                           mean(leaves, lambda l: cells[l][("vrp", p)][m]),
                                           fraction=frac)
                    t_str = _fmt(d.total, frac)
                    sh = "—" if d.share is None else f"{d.share:.0%}"
                    cols.append(f"{_fmt(d.arch, frac)} / {_fmt(d.planner, frac)} / {sh}")
                out.append(f"| {s} | {label} | {t_str} | " + " | ".join(cols) + " |")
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
                                       for x in ("arch_main", "planner_main", "interaction")))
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
```

- [ ] **Step 6: 确认脚本可导入(22 需要 18 实例全量数据,完整试跑在 Task 8)**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -c "import runpy, sys; sys.argv=['x']; sys.path.insert(0, 'scripts'); runpy.run_path('scripts/22_summarise_planner_ablation.py', run_name='not_main')"`
Expected: 无输出、无异常(`run_name` 不是 `__main__` ⇒ 只执行导入与定义,不读数据)

- [ ] **Step 7: 全量回归 + 提交**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest -q`
Expected: `437 passed, 1 skipped`

```bash
git add VRPSimulation/vrpsim/ablation.py VRPSimulation/scripts/22_summarise_planner_ablation.py VRPSimulation/tests/test_planner_ablation.py
git commit -m "feat(exp3): 分解/析因/符号检验口径 + 22 汇总脚本"
```

---

### Task 8: 全量批跑、汇总、验收与报告入库

**Files:**
- 生成: `VRPSimulation/logs/ablation/**`、`VRPSimulation/logs/planner_ablation_summary.md`、`VRPSimulation/logs/ablation/exact_invariance.md`
- Modify: `VRPSimulation/vrpsim/contracts/DECISIONS.md`(D28 末尾追加"落地"小节,A0)

- [ ] **Step 1: 全量批跑(后台运行;② exact 每实例约 30 s OR-Tools,其余很快)**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/21_run_planner_ablation.py`
Expected: 288 行运行记录;末行 `exact 不变性:18/18 一致`;退出码 0。
**若 `✗` 出现 ⇒ 停止,不写报告,把 `exact_invariance.md` 提交 A0。**
⚠ 批跑期间不要并发跑测试或其它重负载(R24 教训:挂钟噪声)。

- [ ] **Step 2: 汇总**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/22_summarise_planner_ablation.py`
Expected: `→ .../logs/planner_ablation_summary.md`

- [ ] **Step 3: 人工可读核查(贴出以下三项实际内容,不信自报)**

1. 健康表中 ⚠ 的格子清单(若有,逐个写明是超时还是漏点)
2. 至少一个场景的分解行,手算核对 `A + P == T`
3. 鲁棒性表中 greedy 与 random 的 wins 方向是否一致 —— 如实写,不预设结论

- [ ] **Step 4: 全量回归**

Run: `D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest -q`
Expected: `437 passed, 1 skipped`

- [ ] **Step 5: D28 追加"落地"小节(A0)**

在 D28 末尾追加:
```markdown
### 落地(2026-09-25 之后,按实际提交填写 commit 号)
- 契约 / 朴素规划器 / ① ② 接入 / 21 / 22 的 commit 号
- `logs/ablation/exact_invariance.md`:18/18 逐位一致
- 汇总:`logs/planner_ablation_summary.md`
```
(commit 号以 `git log --oneline` 实际输出填写。)

- [ ] **Step 6: 报告入库(logs/ 被 .gitignore,仿 arms_summary.md 用 -f)**

```bash
git add -f VRPSimulation/logs/planner_ablation_summary.md VRPSimulation/logs/ablation/exact_invariance.md
git add VRPSimulation/vrpsim/contracts/DECISIONS.md
git commit -m "results(exp3): 18 实例 x 2 架构 x 4 规划器消融汇总;① exact 18/18 逐位不变"
```
