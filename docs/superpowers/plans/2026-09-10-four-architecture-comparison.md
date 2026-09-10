# 四架構比較実験 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `VRPSimulation` 现有三方法对比之上新增第 4 类架构(同质自適応 AUV × N,默认 N=1)与 6 个受控合成场景,回答「提出架构在哪些情景下有效」。

**Architecture:** 三块互相独立的新代码 —— (a) `synth.py` 以真实 Mothra 22 点为锚、按其实测簇统计补点,产出与真实场景**同格式**的 `world.npz`,下游脚本零改动;(b) `adaptive.py` 实现同质自適応 AUV(声呐探査 + 贪心绕路観測 + 模式切换成本),North 分段、机间无协调;(c) `contracts/metrics.py` 由 3 方法扩至 4,均衡族用既有 `applies_to` 机制对单机结构性排除。

**Tech Stack:** Python 3.10(conda env `auv_py310`)、numpy、pytest、OR-Tools(仅 ②)。解释器绝对路径 `D:/nixingxing/Anaconda/envs/auv_py310/python.exe`。

**Spec:** `docs/superpowers/specs/2026-09-10-four-architecture-comparison-design.md`

## Global Constraints

- **工作分支 `numerical-sim`**。不推送远程,不动 `main`。
- **坐标基准 = `eff692b` 配准后**(纯刚体平移 dN=−5.00 / dE=+2.25 m,严格等距)。
- **不改** `msim/`、**不改** `Bethmetory_data_process/`、**不改** ①②③ 的数值行为。
- **不改** `build_world_for_scenario` —— 合成场景走独立构建路径。
- 契约文件(`vrpsim/contracts/*`)只由 A0 改;每个文件归属唯一,禁止两处并行改同一文件。
- **不信自报**:任务完成以真实跑过的测试为准。每个任务结束必须贴出 pytest 实际输出。
- 现有基线 **335 passed / 2 failed / 1 skipped**(两个 failed 由 Task 0 修复)。Task 0 之后任何任务都不得让通过数下降。
- 全部新代码注释与 docstring 用**简体中文**,与仓库既有风格一致。
- 标定常数(逐位照抄,不许重算、不许四舍五入到更少位):
  - 簇规模多重集 `(6, 5, 5, 3, 3)`
  - 簇内**每轴** σ = `7.186` m(无偏,自由度 17)
  - 最小间距 = `2.68` m
  - 单链接聚类 eps = `22.0` m
  - 观测池化 2D RMS = `8.933` m
  - 模式切换成本默认 `100.0` s(单次;每次绕路计 2 次)

---

## File Structure

| 文件 | 职责 | 动作 |
|---|---|---|
| `vrpsim/contracts/synth.py` | 合成场景的标定常数、簇成员表、6 个场景规格 | 新建 |
| `vrpsim/synth.py` | 簇采样生成器 + S5 整簇丢弃 + 世界构建落盘 | 新建 |
| `vrpsim/contracts/adaptive.py` | `AdaptiveConfig`(代理 `MissionConfig`)+ 模式常量 | 新建 |
| `vrpsim/adaptive.py` | `AdaptiveResult` + `run_adaptive` + save/load | 新建 |
| `vrpsim/contracts/metrics.py` | `SCENARIO_ADAPTIVE`;均衡族 `applies_to` 排除 | 修改 |
| `scripts/16_build_synth_scenarios.py` | 构建并落盘 6 个场景 | 新建 |
| `scripts/17_compare_arms.py` | 五臂对比 + 出表 | 新建 |
| `tests/test_synth.py` | Task 1–3 验收 | 新建 |
| `tests/test_adaptive.py` | Task 5–7 验收 | 新建 |
| `tests/test_dataset_ned.py` | 深度区间放宽 | 修改 |
| `tests/test_mission.py` | 删除脆弱断言 | 修改 |
| `tests/test_metrics.py` | 四方法扩展验收 | 修改 |

---

## Task 0: 修复两个被 `eff692b` 配准撑破的既有测试

配准把热液口移到局部地形高点上,深度普遍变浅(+1.47 ~ +17.27 m,中位 +7.69 m),
撑破了两个按配准前数据钉死的断言。**这两个都不是 D24 造成的。**

**Files:**
- Modify: `VRPSimulation/tests/test_dataset_ned.py:71`
- Modify: `VRPSimulation/tests/test_mission.py:339-366`

**Interfaces:**
- Consumes: 无
- Produces: 干净的 **337 passed / 1 skipped** 基线,后续所有任务以此为准

- [ ] **Step 1: 确认两个失败真实存在**

```bash
cd D:/nixingxing/python_ws/Master_research/VRPSimulation
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest \
  tests/test_dataset_ned.py::test_depth_is_down_positive \
  tests/test_mission.py::test_planner_uses_both_follower_positions -q
```

Expected: `2 failed`。第一个 `assert np.float64(2245.923) > 2250.0`;第二个 `assert 5 < 5`。

- [ ] **Step 2: 放宽深度下界**

`tests/test_dataset_ned.py` 第 69–72 行整体替换为:

```python
def test_depth_is_down_positive(ds):
    """D 向下为正:海底在海面下 ~2.25 km ⇒ 全为大正数。

    ⚠ 下界 2240 而非 2250:`eff692b`(2026-09-04 刚体配准到多波束地形)把
    热液口移到局部地形高点上,28 点的 `seafloor_depth_m` 全部变浅
    1.47~17.27 m(中位 7.69 m),最浅一点到 2245.923 m。配准的目标函数
    就是「minimises sum of detrended residuals」⇒ 变浅是**预期行为**,
    不是数据损坏。本断言测的是**符号与量级**,不是精确区间。
    """
    assert ds.depth_D_m.min() > 2240.0
    assert ds.depth_D_m.max() < 2290.0
```

- [ ] **Step 3: 删除 `test_planner_uses_both_follower_positions` 的脆弱断言**

`tests/test_mission.py` 第 364 行的 `assert near[0].n_real < far[0].n_real, ...` **整行删除**,
并把该函数的 docstring(第 340–343 行)替换为:

```python
    """§4:规划要用**两台**的当前位置(否则 min-max 无从谈起)。

    把另一台挪到目标群正中,**队友那条路线应当变长**(活分给它了)。

    ⚠ 这里**不能**断言"请求方的路线变短"。实测(池 9 点,窗口 N∈[350,450]):

        求解器   坐标      far          near
        greedy   配准前    (5, 0)  ->   (3, 5)     请求方变少
        greedy   配准后    (5, 0)  ->   (5, 4)     请求方不变
        exact    配准前    (5, 0)  ->   (5, 4)     请求方不变
        exact    配准后    (5, 0)  ->   (5, 4)     请求方不变

    请求方本来就**没有超载**(截断上限 5),队友近了只是把**剩下**的 4 个
    接走,请求方没有理由变少。"请求方变少"只在「贪心 + 配准前坐标」这一个
    组合下偶然成立 —— 它是巧合,不是性质。真正证明"用上了队友位置"的是
    队友那条路线从 0 变成 4,这一条在四种组合下全部成立。
    """
```

- [ ] **Step 4: 跑这两个测试,确认转绿**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest \
  tests/test_dataset_ned.py::test_depth_is_down_positive \
  tests/test_mission.py::test_planner_uses_both_follower_positions -q
```

Expected: `2 passed`。

- [ ] **Step 5: 跑全套,确认基线干净**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest -q 2>&1 | tail -5
```

Expected: `337 passed, 1 skipped`。**贴出实际输出。**

- [ ] **Step 6: 提交**

```bash
cd D:/nixingxing/python_ws/Master_research
git add VRPSimulation/tests/test_dataset_ned.py VRPSimulation/tests/test_mission.py
git commit -m "test: 修复两个被 eff692b 配准撑破的断言

test_depth_is_down_positive: 下界 2250 -> 2240。配准把热液口移到局部地形
高点,深度全部变浅 1.47~17.27 m(中位 7.69),最浅到 2245.923 —— 是配准
目标函数的预期行为。断言测的是符号与量级,不是精确区间。

test_planner_uses_both_follower_positions: 删除'请求方路线变短'这条断言。
它只在(贪心 + 配准前坐标)一个组合下成立;用精确解跑,它在配准前就已失败。
请求方本就未超载(截断上限 5),没有理由变少。保留的'队友路线变长'
(0 -> 4)在四种组合下全部成立,那才是真正证明用上了队友位置的断言。"
```

---

## Task 1: `contracts/synth.py` — 标定常数与场景规格

**Files:**
- Create: `VRPSimulation/vrpsim/contracts/synth.py`
- Test: `VRPSimulation/tests/test_synth.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `MOTHRA_CLUSTERS: Dict[str, Tuple[int, ...]]`(簇名 → waypoint_id 元组)
  - `MOTHRA_CLUSTER_SIZES: Tuple[int, ...] = (6, 5, 5, 3, 3)`
  - `MOTHRA_INTRA_SIGMA_M: float = 7.186`
  - `MOTHRA_MIN_SEPARATION_M: float = 2.68`
  - `MOTHRA_MIN_CLUSTER_CENTER_SEP_M: float = 41.93`
  - `MOTHRA_CLUSTER_EPS_M: float = 22.0`
  - `MOTHRA_OBS_INTRA_RMS_M: float = 8.933`
  - `CLUSTER_CENTER_MARGIN_SIGMA: float = 2.0`
  - `SynthScenarioSpec`(frozen dataclass)
  - `SYNTH_SCENARIOS: Tuple[SynthScenarioSpec, ...]`(6 个)
  - `spec_by_id(scenario_id: str) -> SynthScenarioSpec`

- [ ] **Step 1: 写失败测试**

新建 `VRPSimulation/tests/test_synth.py`:

```python
# -*- coding: utf-8 -*-
"""合成场景(D25)的验收测试。"""
import numpy as np
import pytest

from vrpsim.contracts.synth import (MOTHRA_CLUSTERS, MOTHRA_CLUSTER_EPS_M,
                                    MOTHRA_CLUSTER_SIZES, MOTHRA_INTRA_SIGMA_M,
                                    MOTHRA_MIN_SEPARATION_M, MOTHRA_OBS_INTRA_RMS_M,
                                    SYNTH_SCENARIOS, spec_by_id)
from vrpsim.world import build_mothra_world


@pytest.fixture(scope="module")
def ds():
    return build_mothra_world().dataset


def test_cluster_table_partitions_all_22_targets(ds):
    """5 个簇必须是 22 个 waypoint_id 的一个**划分**:无重、无漏。"""
    allocated = [w for ids in MOTHRA_CLUSTERS.values() for w in ids]
    assert len(allocated) == 22, f"簇成员合计 {len(allocated)},应为 22"
    assert len(set(allocated)) == 22, "簇之间有重复的 waypoint_id"
    assert set(allocated) == set(int(w) for w in ds.waypoint_id)


def test_cluster_table_matches_single_linkage_on_real_data(ds):
    """簇成员表不是手写的:必须与真实数据上 eps=22 m 的单链接连通分量一致。"""
    T = ds.targets_ned
    n = ds.n
    D = np.hypot(T[:, 0:1] - T[:, 0], T[:, 1:2] - T[:, 1])
    lab = -np.ones(n, dtype=int)
    c = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        stack = [i]
        lab[i] = c
        while stack:
            j = stack.pop()
            for k in np.where((D[j] <= MOTHRA_CLUSTER_EPS_M) & (lab < 0))[0]:
                lab[k] = c
                stack.append(k)
        c += 1
    assert c == 5, f"eps={MOTHRA_CLUSTER_EPS_M} m 下应得 5 簇,实得 {c}"

    computed = {frozenset(int(w) for w in ds.waypoint_id[lab == g]) for g in range(c)}
    declared = {frozenset(ids) for ids in MOTHRA_CLUSTERS.values()}
    assert computed == declared


def test_cluster_sizes_constant_matches_table():
    sizes = tuple(sorted((len(v) for v in MOTHRA_CLUSTERS.values()), reverse=True))
    assert sizes == MOTHRA_CLUSTER_SIZES


def test_min_separation_equals_real_nearest_neighbour_floor(ds):
    """最小间距阈值必须等于真实数据自身的最近邻下限(保留 2 位小数)。"""
    T = ds.targets_ned
    D = np.hypot(T[:, 0:1] - T[:, 0], T[:, 1:2] - T[:, 1])
    np.fill_diagonal(D, np.inf)
    assert round(float(D.min(axis=1).min()), 2) == MOTHRA_MIN_SEPARATION_M


def test_intra_sigma_is_unbiased_per_axis_not_2d_rms(ds):
    """σ 必须是**无偏、每轴**口径。用有偏值或 2D RMS 都会被这条挡下。"""
    T = ds.targets_ned
    tot_sq = 0.0
    df = 0
    for ids in MOTHRA_CLUSTERS.values():
        idx = [int(np.where(ds.waypoint_id == w)[0][0]) for w in ids]
        P = T[idx]
        tot_sq += float(((P - P.mean(axis=0)) ** 2).sum())
        df += len(idx) - 1
    assert df == 17
    sigma_unbiased = np.sqrt(tot_sq / (2 * df))
    obs_rms = np.sqrt(tot_sq / T.shape[0])
    assert abs(sigma_unbiased - MOTHRA_INTRA_SIGMA_M) < 5e-4
    assert abs(obs_rms - MOTHRA_OBS_INTRA_RMS_M) < 5e-4
    # 反向守护:σ 不等于 2D RMS,也不等于有偏值
    assert abs(MOTHRA_INTRA_SIGMA_M - MOTHRA_OBS_INTRA_RMS_M) > 1.0
    assert abs(MOTHRA_INTRA_SIGMA_M - np.sqrt(tot_sq / (2 * T.shape[0]))) > 0.5


def test_six_scenarios_declared_with_expected_geometry():
    got = {s.scenario_id: (s.north_extent_m, s.east_extent_m, s.n_new_clusters)
           for s in SYNTH_SCENARIOS}
    assert got == {
        "S0": (500.0, 100.0, 0),
        "S1": (500.0, 100.0, 5),
        "S2": (1000.0, 100.0, 5),
        "S3": (500.0, 200.0, 5),
        "S5a": (500.0, 100.0, 0),
        "S5b": (500.0, 100.0, 0),
    }


def test_s2_s3_sample_only_the_newly_extended_region():
    s2 = spec_by_id("S2")
    assert s2.sample_region_north_m == (500.0, 1000.0)
    assert s2.sample_region_east_m == (0.0, 100.0)
    s3 = spec_by_id("S3")
    assert s3.sample_region_north_m == (0.0, 500.0)
    assert s3.sample_region_east_m == (100.0, 200.0)
    # S1 无新增区域 ⇒ 全场采样
    s1 = spec_by_id("S1")
    assert s1.sample_region_north_m == (0.0, 500.0)
    assert s1.sample_region_east_m == (0.0, 100.0)


def test_s5_keeps_whole_clusters_only():
    assert spec_by_id("S5a").keep_clusters == ("C1", "C2", "C5")
    assert spec_by_id("S5b").keep_clusters == ("C2", "C5")
    assert spec_by_id("S0").keep_clusters is None
```

- [ ] **Step 2: 跑测试,确认失败**

```bash
cd D:/nixingxing/python_ws/Master_research/VRPSimulation
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_synth.py -q
```

Expected: FAIL,`ModuleNotFoundError: No module named 'vrpsim.contracts.synth'`。

- [ ] **Step 3: 写 `contracts/synth.py`**

```python
# -*- coding: utf-8 -*-
"""[第0层][A0 冻结 D25] 合成场景的标定常数与场景规格。

==================================================================
这些数是怎么来的
==================================================================
全部**实测**自 `eff692b` 配准后的真实 Mothra 22 点(`data/scenarios/mothra/world.npz`),
不是拍脑袋的参数。配准是纯刚体平移(dN=-5.00 / dE=+2.25 m,严格等距),故
簇结构、簇内散布、最近邻分布与配准前**逐位相同**,只有绝对坐标平移。

单链接连通分量在 eps in [20, 25] m 上稳定给出 **5 簇,规模 {6,5,5,3,3},散点 0 个**:

    簇  waypoint_id   n   North 范围        East 范围       簇内 2D RMS  命名复合体
    C1  1-5           5   71.81- 92.53     8.97-29.28      10.379 m     Stonehenge + 4 无名
    C2  6-8           3  168.97-183.95    40.36-50.76       7.899 m     Cuchalainn
    C3  9-13          5  319.39-337.25    42.50-54.41       8.138 m     Crab Basin
    C4  14-19         6  382.89-407.44    79.62-97.04      10.278 m     Faulty Towers
    C5  20-22         3  427.18-437.14    79.32-84.10       4.650 m     Twin Peaks + 2 无名

⚠ **不能按名字分簇**:6 个"无名点"全部落在 C1 与 C5 内部,按名字统计会错误地
  得出"散点占 27%"。必须按空间聚类。

==================================================================
sigma 的口径:**每轴、无偏**。两处都极易写错
==================================================================
    观测池化 2D RMS(按点加权,分母 n=22)      8.933 m
    每轴 sigma,有偏(分母 2n)                 6.317 m
    每轴 sigma,无偏(分母 2 * sum(k_i - 1)=34) 7.186 m   <- 用这个

写错的后果(20000 次蒙特卡洛,按真实簇规模 {6,5,5,3,3} 重采样):
    用 sigma=8.933(误把 2D RMS 当每轴)-> 生成簇 2D RMS 12.6 m,**偏大 41%**
    用 sigma=6.317(有偏)               -> 生成簇 2D RMS  7.80 m,**偏紧 12.7%**
    用 sigma=7.186(无偏)               -> 生成簇 2D RMS  8.85 m,**偏差 -0.9%**  <- 正确

有偏值偏紧的原因是小簇(n=3)的自由度损失。`tests/test_synth.py` 用反向断言把
这两种错法都挡住了。

==================================================================
最小间距 2.68 m
==================================================================
= 真实数据**自身**的最近邻下限 ⇒ 任何一对合成点都不会比任何一对真实点更近,
"几乎重合"被结构性排除。North 方向**不加**任何分离约束:簇内高斯散布本就
产生大量 North 相近的点对,这正是真实 Mothra 的样子(C1 的 5 点挤在 21 m 内)。

⚠ 2.68 m **小于**相机横向 footprint 6.0 m,即两个目标可能落进同一相机幅宽内。
  真实数据本就如此;仿真仍按"每个目标各自访问、各自 dwell"结算 —— 这是
  **继承自现有实现**的保守口径,非本次新引入。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

__all__ = [
    "MOTHRA_CLUSTERS", "MOTHRA_CLUSTER_SIZES", "MOTHRA_CLUSTER_EPS_M",
    "MOTHRA_INTRA_SIGMA_M", "MOTHRA_OBS_INTRA_RMS_M", "MOTHRA_MIN_SEPARATION_M",
    "CLUSTER_CENTER_MARGIN_SIGMA", "SynthScenarioSpec", "SYNTH_SCENARIOS",
    "spec_by_id",
]

# --- 实测标定常数(逐位照抄,不许重算)---------------------------------------
MOTHRA_CLUSTERS: Dict[str, Tuple[int, ...]] = {
    "C1": (1, 2, 3, 4, 5),
    "C2": (6, 7, 8),
    "C3": (9, 10, 11, 12, 13),
    "C4": (14, 15, 16, 17, 18, 19),
    "C5": (20, 21, 22),
}
MOTHRA_CLUSTER_SIZES: Tuple[int, ...] = (6, 5, 5, 3, 3)   # 降序
MOTHRA_CLUSTER_EPS_M: float = 22.0        # 单链接聚类阈值(eps in [20,25] 稳定)
MOTHRA_INTRA_SIGMA_M: float = 7.186       # **每轴**标准差,**无偏**(df=17)
MOTHRA_OBS_INTRA_RMS_M: float = 8.933     # 观测池化 2D RMS,仅供校验,**不是** sigma
MOTHRA_MIN_SEPARATION_M: float = 2.68     # = 真实最近邻下限

# 新簇中心之间的最小间距 = 真实簇中心的最小间距(C4-C5 = 41.93 m)。
# 不加这条约束,5 个中心在 500x100 里均匀撒点会有相当概率挨得比 eps=22 m 还近,
# 两个簇糊成一个 => "5 簇、规模 {6,5,5,3,3}"这条不变量就名存实亡。
# 实测佐证:真实簇的**簇间最近点对**距离是 26.53 m(同样 C4-C5),恰好大于
# eps=22 m —— 这正是单链接能把 22 个点干净切成 5 簇的原因。
MOTHRA_MIN_CLUSTER_CENTER_SEP_M: float = 41.93

# 簇中心距采样区边界的最小距离,取 2 sigma ⇒ 各轴约 95% 簇内质量落在区内,
# 重采样成为罕见事件,不扭曲散布统计。
CLUSTER_CENTER_MARGIN_SIGMA: float = 2.0


@dataclass(frozen=True)
class SynthScenarioSpec:
    """一个合成场景的完整规格。真实 22 点永远原位保留,新点按簇采样补入。"""

    scenario_id: str
    north_extent_m: float
    east_extent_m: float
    # 新增簇数。恒 5(= 真实簇数)或 0(S0 / S5 不补点)。
    n_new_clusters: int
    # 新簇中心的采样区域。有新扩区域时**只在新区域采**(真实段密度不被污染);
    # 无新区域(S1)时为全场。
    sample_region_north_m: Tuple[float, float]
    sample_region_east_m: Tuple[float, float]
    # None = 保留全部 22 点;否则为要保留的簇名元组(整簇丢弃,S5)。
    keep_clusters: Optional[Tuple[str, ...]] = None

    def __post_init__(self) -> None:
        if self.n_new_clusters < 0:
            raise ValueError(f"n_new_clusters 须 >=0,收到 {self.n_new_clusters}")
        if self.n_new_clusters and self.keep_clusters is not None:
            raise ValueError(
                f"{self.scenario_id}:补点与整簇丢弃不许同时用 —— "
                "两者会让'密度'与'聚类度'两个因子混在一起。")
        for name in (self.keep_clusters or ()):
            if name not in MOTHRA_CLUSTERS:
                raise ValueError(f"未知簇名 {name!r};合法值 {sorted(MOTHRA_CLUSTERS)}")


# 六个场景。三条单因子对比:
#   密度轴(场地/形状全同): S5b(1.2) -> S5a(2.2) -> S0(4.4) -> S1(8.8) 个/ha
#   场地规模轴(密度/車道全同): S0(5 ha) -> S2(10 ha)
#   形状/車道数轴: S2 vs S3 —— 面积、点数、密度三者全同,只有長宽比 10.0 vs 2.5
#                  ⇒ Leader 車道数 1 vs 2(車道间距 = 声呐幅宽 100 m,恒定)
SYNTH_SCENARIOS: Tuple[SynthScenarioSpec, ...] = (
    SynthScenarioSpec("S0", 500.0, 100.0, 0, (0.0, 500.0), (0.0, 100.0)),
    SynthScenarioSpec("S1", 500.0, 100.0, 5, (0.0, 500.0), (0.0, 100.0)),
    SynthScenarioSpec("S2", 1000.0, 100.0, 5, (500.0, 1000.0), (0.0, 100.0)),
    SynthScenarioSpec("S3", 500.0, 200.0, 5, (0.0, 500.0), (100.0, 200.0)),
    SynthScenarioSpec("S5a", 500.0, 100.0, 0, (0.0, 500.0), (0.0, 100.0),
                      keep_clusters=("C1", "C2", "C5")),  # 11 点,3 簇,North 跨度 365.33 m
                      # = 全集跨度,11 点整簇子集里最大(裁决 R7);C1+C4 只有 335.63 m
    SynthScenarioSpec("S5b", 500.0, 100.0, 0, (0.0, 500.0), (0.0, 100.0),
                      keep_clusters=("C2", "C5")),   # 6 点,North 跨度 268.2 m
)


def spec_by_id(scenario_id: str) -> SynthScenarioSpec:
    for s in SYNTH_SCENARIOS:
        if s.scenario_id == scenario_id:
            return s
    raise KeyError(f"未知合成场景 {scenario_id!r};"
                   f"合法值 {[s.scenario_id for s in SYNTH_SCENARIOS]}")
```

- [ ] **Step 4: 跑测试,确认通过**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_synth.py -q
```

Expected: `8 passed`。**贴出实际输出。**

- [ ] **Step 5: 提交**

```bash
cd D:/nixingxing/python_ws/Master_research
git add VRPSimulation/vrpsim/contracts/synth.py VRPSimulation/tests/test_synth.py
git commit -m "feat(D25): 合成场景契约 — 标定常数与六场景规格

标定常数全部实测自配准后的真实 Mothra 22 点:5 簇 {6,5,5,3,3}、
每轴 sigma 7.186 m(无偏,df=17)、最小间距 2.68 m(= 真实最近邻下限)。

测试不接受手写的簇表:test_cluster_table_matches_single_linkage_on_real_data
在真实数据上重算 eps=22 m 的单链接连通分量并逐簇比对。
sigma 的口径由 test_intra_sigma_is_unbiased_per_axis_not_2d_rms 双向守护,
误用 2D RMS(偏大 41%)或有偏值(偏紧 12.7%)都会被挡下。"
```

---

## Task 2: `vrpsim/synth.py` — 簇采样生成器

**Files:**
- Create: `VRPSimulation/vrpsim/synth.py`
- Modify: `VRPSimulation/tests/test_synth.py`(追加)

**Interfaces:**
- Consumes: Task 1 的 `MOTHRA_CLUSTER_SIZES`、`MOTHRA_INTRA_SIGMA_M`、`MOTHRA_MIN_SEPARATION_M`、`MOTHRA_MIN_CLUSTER_CENTER_SEP_M`、`CLUSTER_CENTER_MARGIN_SIGMA`、`SynthScenarioSpec`
- Produces:
  - `sample_new_targets(existing_ned, spec, rng) -> Tuple[np.ndarray, Tuple[int, ...]]`
    - `[0]` = `(22, 2)` float64 新点坐标 `[N, E]`,**按簇顺序连续存放**
    - `[1]` = 实际用的簇规模序列(`MOTHRA_CLUSTER_SIZES` 的一个排列),供调用方切片分簇
    - `spec.n_new_clusters == 0` 时返回 `((0, 2) 空数组, ())`
  - `MAX_REJECTION_TRIES: int = 10000`
  - `MAX_CENTER_TRIES: int = 1000`

- [ ] **Step 1: 追加失败测试到 `tests/test_synth.py`**

```python
# ---------------- Task 2:采样器 ----------------
from vrpsim.contracts.synth import CLUSTER_CENTER_MARGIN_SIGMA
from vrpsim.synth import sample_new_targets


def _new(spec_id, seed, ds):
    """只要点坐标的简写。`sample_new_targets` 返回 (pts, sizes)。"""
    pts, _sizes = sample_new_targets(ds.targets_ned, spec_by_id(spec_id),
                                     np.random.default_rng(seed))
    return pts


def test_new_point_count_is_always_22_regardless_of_seed(ds):
    """新增点数恒为 22 = sum(6,5,5,3,3),与 seed 无关。"""
    for seed in range(5):
        assert _new("S1", seed, ds).shape == (22, 2)


def test_new_cluster_size_multiset_is_invariant_under_seed(ds):
    """spec 9.1-2:新簇规模多重集恒为 {6,5,5,3,3},seed 只换排列顺序。

    断言的是生成器**实际用的**规模序列,不是对生成结果重新聚类的结果 ——
    后者是个会因合法几何而失败的代理:两个中心即便隔了 41.93 m,各自散开
    2 sigma (14.4 m) 后最近点对仍可能落进 eps=22 m 内而被单链接并成一簇。
    那不是 bug,但会让断言假红。测不变量本身,不测它的影子。

    这条比"点数恒 22"强:总数对了但规模分布漂了(比如 5 簇各 4-5 点)
    会破坏"簇内结构与真实一致"这个前提,而点数断言察觉不到。
    """
    for seed in range(6):
        _pts, sizes = sample_new_targets(
            ds.targets_ned, spec_by_id("S1"), np.random.default_rng(seed))
        assert tuple(sorted(sizes, reverse=True)) == MOTHRA_CLUSTER_SIZES, \
            f"seed={seed} 的新簇规模 {sizes},应为 {MOTHRA_CLUSTER_SIZES}"
        assert sum(sizes) == 22


def test_new_cluster_centres_respect_the_real_minimum_separation(ds):
    """新簇中心彼此 **且与真实簇中心** 间距 >= 41.93 m。

    与真实簇也要分开这一条,是 S1「簇数 5 -> 10」的成立条件:新簇贴到真实簇上
    就并成一个,"密度翻倍"会退化成"簇内变密"—— 那是被明确否掉的另一种口径。
    四个采样区的可行性已实测(各 200 个 seed 全部成功),这条不会假红。
    """
    from vrpsim.contracts.synth import MOTHRA_MIN_CLUSTER_CENTER_SEP_M
    from vrpsim.synth import real_cluster_centres
    real = real_cluster_centres(ds.targets_ned)
    assert real.shape == (5, 2)
    for seed in range(6):
        pts, sizes = sample_new_targets(
            ds.targets_ned, spec_by_id("S1"), np.random.default_rng(seed))
        centres, lo = [], 0
        for k in sizes:
            centres.append(pts[lo:lo + k].mean(axis=0))
            lo += k
        allc = np.vstack([real, np.asarray(centres)])
        D = np.hypot(allc[:, 0:1] - allc[:, 0], allc[:, 1:2] - allc[:, 1])
        np.fill_diagonal(D, np.inf)
        # 簇内点的均值与采样时的中心有 O(sigma/sqrt(k)) 的偏差,留 1 sigma 余量
        assert D.min() >= MOTHRA_MIN_CLUSTER_CENTER_SEP_M - MOTHRA_INTRA_SIGMA_M


def test_min_cluster_centre_separation_matches_real_data(ds):
    """41.93 m 不是拍的:必须等于真实 5 簇中心的最小两两间距。"""
    from vrpsim.contracts.synth import MOTHRA_MIN_CLUSTER_CENTER_SEP_M
    centres = []
    for ids in MOTHRA_CLUSTERS.values():
        idx = [int(np.where(ds.waypoint_id == w)[0][0]) for w in ids]
        centres.append(ds.targets_ned[idx].mean(axis=0))
    C = np.asarray(centres)
    D = np.hypot(C[:, 0:1] - C[:, 0], C[:, 1:2] - C[:, 1])
    np.fill_diagonal(D, np.inf)
    assert abs(float(D.min()) - MOTHRA_MIN_CLUSTER_CENTER_SEP_M) < 0.01


def test_min_separation_holds_against_real_and_synthetic(ds):
    """全场任意两点间距 >= 2.68 m,含真实-合成与合成-合成。"""
    for seed in range(5):
        new = _new("S1", seed, ds)
        allpts = np.vstack([ds.targets_ned, new])
        D = np.hypot(allpts[:, 0:1] - allpts[:, 0], allpts[:, 1:2] - allpts[:, 1])
        np.fill_diagonal(D, np.inf)
        assert D.min() >= MOTHRA_MIN_SEPARATION_M - 1e-9


def test_same_seed_reproduces_bitwise(ds):
    a = _new("S1", 7, ds)
    b = _new("S1", 7, ds)
    assert np.array_equal(a, b)
    c = _new("S1", 8, ds)
    assert not np.array_equal(a, c)


def test_s2_new_points_all_inside_the_extended_region(ds):
    for seed in range(5):
        new = _new("S2", seed, ds)
        assert new[:, 0].min() >= 500.0
        assert new[:, 0].max() <= 1000.0
        assert 0.0 <= new[:, 1].min() and new[:, 1].max() <= 100.0


def test_s3_new_points_all_inside_the_widened_region(ds):
    for seed in range(5):
        new = _new("S3", seed, ds)
        assert new[:, 1].min() >= 100.0
        assert new[:, 1].max() <= 200.0
        assert 0.0 <= new[:, 0].min() and new[:, 0].max() <= 500.0


def test_generated_clusters_reproduce_observed_intra_rms(ds):
    """标定回归:生成簇的观测 2D RMS 须落在真实 8.933 m 的 +-3% 内。

    这条是 spec 9.1-6b。它同时是 sigma 口径的反向守护:若把每轴 sigma 误设为
    2D RMS(8.933),生成簇 RMS 会到 ~12.6 m,远超容差。
    """
    rms = []
    for seed in range(40):
        new, sizes = sample_new_targets(ds.targets_ned, spec_by_id("S1"),
                                        np.random.default_rng(seed))
        # 点按簇顺序连续存放 ⇒ 用生成器返回的 sizes 累积切片还原分簇
        lo = 0
        sq = 0.0
        for k in sizes:
            P = new[lo:lo + k]
            sq += float(((P - P.mean(axis=0)) ** 2).sum())
            lo += k
        rms.append(np.sqrt(sq / 22))
    mean_rms = float(np.mean(rms))
    assert abs(mean_rms - MOTHRA_OBS_INTRA_RMS_M) / MOTHRA_OBS_INTRA_RMS_M < 0.03, \
        f"生成簇 2D RMS 均值 {mean_rms:.3f} m 偏离真实 {MOTHRA_OBS_INTRA_RMS_M} m 超过 3%"


def test_cluster_centres_respect_margin(ds):
    """簇中心距采样区边界 >= 2 sigma。"""
    margin = CLUSTER_CENTER_MARGIN_SIGMA * MOTHRA_INTRA_SIGMA_M
    assert margin > 14.0   # 2 * 7.186 = 14.372
    for seed in range(5):
        new, sizes = sample_new_targets(ds.targets_ned, spec_by_id("S2"),
                                        np.random.default_rng(seed))
        lo = 0
        for k in sizes:
            c = new[lo:lo + k].mean(axis=0)
            lo += k
            # 中心是簇内点的均值,不严格等于采样时的中心,只断言落在采样区内
            assert 500.0 - 1e-6 <= c[0] <= 1000.0 + 1e-6
            assert 0.0 - 1e-6 <= c[1] <= 100.0 + 1e-6
```

- [ ] **Step 2: 跑测试,确认失败**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_synth.py -q
```

Expected: FAIL,`ModuleNotFoundError: No module named 'vrpsim.synth'`。

- [ ] **Step 3: 写 `vrpsim/synth.py` 的采样部分**

```python
# -*- coding: utf-8 -*-
"""[第1层][D25] 合成场景生成器:真实 Mothra 22 点为锚 + 按实测簇统计补点。

设计要点(依据见 `contracts/synth.py` 与 D25):
- **真实点永远原位不动**,waypoint_id 1..22 保持;新点 id 从 23 起。
- 新增点恒为 **5 个新簇**,簇规模取真实多重集 (6,5,5,3,3) 的一个**随机排列**
  => 新增点数**恒等于 22**、簇规模分布与真实**逐位一致**,seed 只控制
  簇中心位置与簇内散布。这是"密度可控"与"统计保真"能同时成立的关键。
- 簇内散布用**每轴、无偏**的 sigma = 7.186 m(见契约里三种写法的对比)。
- 落到区域外的点**重采样**(不截断到边界,以免在边界堆积)。
- 拒绝采样保证与**所有**已有点(真实 + 已生成)间距 >= 2.68 m。
"""
from __future__ import annotations

from typing import List

import numpy as np

from .contracts.synth import (CLUSTER_CENTER_MARGIN_SIGMA, MOTHRA_CLUSTERS,
                              MOTHRA_CLUSTER_SIZES, MOTHRA_INTRA_SIGMA_M,
                              MOTHRA_MIN_CLUSTER_CENTER_SEP_M,
                              MOTHRA_MIN_SEPARATION_M, SynthScenarioSpec)

__all__ = ["sample_new_targets", "MAX_REJECTION_TRIES", "MAX_CENTER_TRIES",
           "real_cluster_centres"]

FLOAT = np.float64

# 单点的拒绝采样上限。真实簇内最近邻中位 5.80 m、下限 2.68 m,sigma=7.186 m 下
# 命中率很高,10000 次是一个"永远不该触发"的保险丝 —— 触发了说明参数被改坏了,
# 应当当场炸而不是悄悄少生成几个点。
MAX_REJECTION_TRIES: int = 10000
# 簇中心的拒绝采样上限,同样是保险丝。
MAX_CENTER_TRIES: int = 1000


def real_cluster_centres(existing_ned: np.ndarray) -> np.ndarray:
    """真实 5 簇的中心。`existing_ned` 须是真实 22 点、按 waypoint_id 1..22 排列。

    用途:新簇中心不仅要彼此隔开 41.93 m,**也要离真实簇中心 41.93 m** ——
    否则 S1 的"簇数 5 -> 10"会名存实亡:新簇贴到真实簇上就并成一个,
    密度翻倍就变成了"簇内变密"(那是被明确否掉的另一种口径)。

    点数不是 22(S5 的子集场景)时返回空数组 —— 那些场景本来就不补点。
    """
    if existing_ned.shape[0] != 22:
        return np.zeros((0, 2), dtype=FLOAT)
    out = []
    for ids in MOTHRA_CLUSTERS.values():
        out.append(existing_ned[[w - 1 for w in ids]].mean(axis=0))
    return np.asarray(out, dtype=FLOAT)


def _far_enough(p: np.ndarray, pts: np.ndarray) -> bool:
    if pts.shape[0] == 0:
        return True
    d = np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1])
    return bool(d.min() >= MOTHRA_MIN_SEPARATION_M)


def sample_new_targets(existing_ned: np.ndarray, spec: SynthScenarioSpec,
                       rng: np.random.Generator
                       ) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """采样 `spec.n_new_clusters` 个新簇。

    返回 `(pts, sizes)`:
      pts   (22, 2) float64,新点坐标 [N, E],**按簇顺序连续存放**
      sizes 实际用的簇规模序列 = MOTHRA_CLUSTER_SIZES 的一个随机排列

    把 `sizes` 一并返回,是为了让调用方能**直接**按簇切片,而不必对结果重新
    聚类 —— 重聚类是个会因合法几何而失败的代理(两个中心即便隔了
    41.93 m,各自散开 2 sigma 后最近点对仍可能落进 eps=22 m 内)。

    `spec.n_new_clusters == 0` 时返回 `(np.zeros((0,2)), ())`。
    """
    if spec.n_new_clusters == 0:
        return np.zeros((0, 2), dtype=FLOAT), ()
    if spec.n_new_clusters != len(MOTHRA_CLUSTER_SIZES):
        raise ValueError(
            f"n_new_clusters 目前只支持 {len(MOTHRA_CLUSTER_SIZES)}(= 真实簇数),"
            f"收到 {spec.n_new_clusters};改它会破坏'新增点数恒 22'这条不变量。")

    n_lo, n_hi = spec.sample_region_north_m
    e_lo, e_hi = spec.sample_region_east_m
    margin = CLUSTER_CENTER_MARGIN_SIGMA * MOTHRA_INTRA_SIGMA_M
    if (n_hi - n_lo) <= 2 * margin or (e_hi - e_lo) <= 2 * margin:
        raise ValueError(
            f"{spec.scenario_id}:采样区域 {n_hi - n_lo:.1f}x{e_hi - e_lo:.1f} m "
            f"放不下 2 sigma = {margin:.2f} m 的边距。")

    sizes = list(MOTHRA_CLUSTER_SIZES)
    rng.shuffle(sizes)

    placed = np.asarray(existing_ned, dtype=FLOAT).reshape(-1, 2).copy()
    out: List[np.ndarray] = []
    # 已占用的簇中心从**真实簇中心**起算(见 real_cluster_centres 的 docstring):
    # S1 在同一块地上补点,新簇必须与真实簇分得开,"簇数 5 -> 10"才成立。
    # S2/S3 的真实簇本就在采样区外,这条对它们无约束力,但保持同一份代码路径。
    centres: List[np.ndarray] = [c for c in real_cluster_centres(placed)]
    n_pre_existing = len(centres)
    for k in sizes:
        # 簇中心:除了离边界 >= 2 sigma,还要离**已放的新簇中心** >= 41.93 m
        # (= 真实簇中心最小间距)。不加这条,5 个中心在 500x100 里均匀撒点
        # 会有相当概率挨得比 eps=22 m 还近,两簇糊成一个,
        # "5 簇 / 规模 {6,5,5,3,3}"这条不变量就名存实亡。
        for _ in range(MAX_CENTER_TRIES):
            cx = rng.uniform(n_lo + margin, n_hi - margin)
            cy = rng.uniform(e_lo + margin, e_hi - margin)
            if not centres:
                break
            C = np.asarray(centres)
            if np.hypot(C[:, 0] - cx, C[:, 1] - cy).min() >= \
                    MOTHRA_MIN_CLUSTER_CENTER_SEP_M:
                break
        else:
            raise RuntimeError(
                f"{spec.scenario_id}:{MAX_CENTER_TRIES} 次内放不下第 "
                f"{len(centres) - n_pre_existing + 1}/{len(sizes)} 个**新**簇中心"
                f"(最小间距 {MOTHRA_MIN_CLUSTER_CENTER_SEP_M} m,已占 "
                f"{len(centres)} 个中心)—— 采样区域太小,不静默降级。"
                "\n⚠ 四个采样区已实测可行(各 200 个 seed 全部成功),"
                "触发这里说明区域或常数被改过。")
        centres.append(np.array([cx, cy], dtype=FLOAT))
        got = 0
        while got < k:
            for _ in range(MAX_REJECTION_TRIES):
                p = np.array([cx + rng.normal(0.0, MOTHRA_INTRA_SIGMA_M),
                              cy + rng.normal(0.0, MOTHRA_INTRA_SIGMA_M)],
                             dtype=FLOAT)
                if not (n_lo <= p[0] <= n_hi and e_lo <= p[1] <= e_hi):
                    continue        # 出区 -> 重采样,不截断到边界
                if not _far_enough(p, placed):
                    continue        # 太近 -> 重采样
                out.append(p)
                placed = np.vstack([placed, p[None, :]])
                got += 1
                break
            else:
                raise RuntimeError(
                    f"{spec.scenario_id}:簇内第 {got + 1}/{k} 个点在 "
                    f"{MAX_REJECTION_TRIES} 次采样内未能满足最小间距 "
                    f"{MOTHRA_MIN_SEPARATION_M} m —— 参数被改坏了,不静默降级。")
    return np.asarray(out, dtype=FLOAT), tuple(sizes)
```

- [ ] **Step 4: 跑测试,确认通过**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_synth.py -q
```

Expected: `18 passed`。**贴出实际输出。**

- [ ] **Step 5: 提交**

```bash
cd D:/nixingxing/python_ws/Master_research
git add VRPSimulation/vrpsim/synth.py VRPSimulation/tests/test_synth.py
git commit -m "feat(D25): 合成场景采样器

新增点恒为 5 个新簇,簇规模取真实多重集 (6,5,5,3,3) 的随机排列 =>
新增点数恒 22 且簇规模分布与真实逐位一致,seed 只控制中心位置与散布。
出区重采样(不截断到边界),拒绝采样保证全场间距 >= 2.68 m。

test_generated_clusters_reproduce_observed_intra_rms 是标定回归:
40 个 seed 的生成簇 2D RMS 均值须落在真实 8.933 m 的 +-3% 内。"
```

---

## Task 3: `vrpsim/synth.py` — S5 整簇丢弃 + 世界构建落盘

**Files:**
- Modify: `VRPSimulation/vrpsim/synth.py`(追加)
- Modify: `VRPSimulation/tests/test_synth.py`(追加)

**Interfaces:**
- Consumes: Task 2 的 `sample_new_targets`
- Produces:
  - `select_kept_clusters(ds: MothraDataset, keep: Tuple[str, ...]) -> MothraDataset`
  - `build_synth_world(spec: SynthScenarioSpec, seed: int, *, res_m: float = 1.0) -> MothraWorld`
  - `synth_scenario_dir(spec_id: str, seed: int) -> str` → `data/scenarios/synth/<id>_seed<k>/`

**关键实现约束:**
- `meta["window"]["lane_spacing_m"]` **必须写 100.0**(声呐幅宽),**不得**写场地 East 跨度。
  spec §3.7:`build_world_for_scenario` 写的是 East 跨度,与运行时 `MissionConfig.window_width_m=100`
  分叉,`01`/`03` 的诊断打印因此与 `04`/`09` 实跑的車道数不符。新代码不得重复这个错。
- `frame` 继承 Mothra 的 `NEDFrame`,仅改 `north_extent_m` / `east_extent_m`。
- 新点属性**按字段分三种策略**(不是统一的有放回抽样,这三种各有理由):
  - `height_m` / `type_` / `depth_D_m` —— 从真实 22 点的经验分布**有放回抽样**(同一 rng),
    以保住 14:8 的类型比与 4–18 m 的高度范围
  - `lon` / `lat` —— 取**最近真实点**的值(确定性,非抽样)。合成点没有真实经纬度;
    随机抽一个会把点放到地理上毫不相干的位置,最近邻至少保持局部一致
  - `sequence_id` —— 赋**全新连续整数**(与 waypoint_id 同值)。它在契约里的语义是
    「源表 Sequence ID,供回溯」,**有放回抽样会产生重复 ID,直接破坏该语义**

- [ ] **Step 1: 追加失败测试**

```python
# ---------------- Task 3:世界构建 ----------------
from vrpsim.synth import build_synth_world, select_kept_clusters


def test_s5a_keeps_exactly_11_points_from_two_whole_clusters(ds):
    sub = select_kept_clusters(ds, ("C1", "C2", "C5"))
    assert sub.n == 11
    assert set(int(w) for w in sub.waypoint_id) == (
        set(MOTHRA_CLUSTERS["C1"]) | set(MOTHRA_CLUSTERS["C2"]) | set(MOTHRA_CLUSTERS["C5"]))
    span = float(sub.targets_ned[:, 0].max() - sub.targets_ned[:, 0].min())
    assert abs(span - 365.33) < 0.1     # = 全集跨度,100% 保留


def test_s5b_keeps_exactly_6_points(ds):
    sub = select_kept_clusters(ds, ("C2", "C5"))
    assert sub.n == 6
    span = float(sub.targets_ned[:, 0].max() - sub.targets_ned[:, 0].min())
    assert abs(span - 268.17) < 0.1


def test_s5_choice_maximises_north_span_among_whole_cluster_subsets(ds):
    """S5a/S5b 的组合必须是"点数达标且 North 跨度最大"的那个,不是随手挑的。"""
    import itertools
    for target_n, chosen in ((11, ("C1", "C2", "C5")), (6, ("C2", "C5"))):
        best_span, best = -1.0, None
        for r in range(1, 6):
            for combo in itertools.combinations(sorted(MOTHRA_CLUSTERS), r):
                n = sum(len(MOTHRA_CLUSTERS[c]) for c in combo)
                if n != target_n:
                    continue
                sub = select_kept_clusters(ds, combo)
                span = float(sub.targets_ned[:, 0].max() - sub.targets_ned[:, 0].min())
                if span > best_span:
                    best_span, best = span, combo
        assert best == chosen, f"n={target_n} 的最大跨度组合是 {best},而规格写的是 {chosen}"


def test_real_targets_stay_bitwise_identical_in_every_scenario(ds):
    """真实 22 点在所有补点场景里坐标逐位不变、id 保持 1..22。"""
    for sid in ("S1", "S2", "S3"):
        for seed in (0, 3):
            mw = build_synth_world(spec_by_id(sid), seed)
            assert np.array_equal(mw.dataset.targets_ned[:22], ds.targets_ned)
            assert np.array_equal(mw.dataset.waypoint_id[:22], ds.waypoint_id)
            assert mw.dataset.n == 44
            assert list(mw.dataset.waypoint_id[22:]) == list(range(23, 45))


def test_scenario_extents_and_lane_spacing(ds):
    """lane_spacing 必须是声呐幅宽 100,不是场地 East 跨度(spec 3.7)。"""
    for sid, (nx, ey) in (("S0", (500.0, 100.0)), ("S2", (1000.0, 100.0)),
                          ("S3", (500.0, 200.0))):
        mw = build_synth_world(spec_by_id(sid), 0)
        assert (mw.world.x_max_m, mw.world.y_max_m) == (nx, ey)
        assert mw.meta["window"]["lane_spacing_m"] == 100.0


def test_s3_runtime_lane_count_is_two():
    """S3(East=200)在运行时口径下必须是 2 車道 —— 这是该场景的全部意义。"""
    from vrpsim.contracts.mission import MissionConfig
    from vrpsim.windows import leader_track
    mw = build_synth_world(spec_by_id("S3"), 0)
    assert len(leader_track(mw.world, MissionConfig().window_width_m)) // 2 == 2
    mw2 = build_synth_world(spec_by_id("S2"), 0)
    assert len(leader_track(mw2.world, MissionConfig().window_width_m)) // 2 == 1


def test_save_load_round_trip_is_bitwise(tmp_path):
    from vrpsim.world import load_world, save_world
    mw = build_synth_world(spec_by_id("S1"), 2)
    p = str(tmp_path / "world.npz")
    save_world(mw, p)
    back = load_world(p)
    assert np.array_equal(back.field, mw.field)
    assert np.array_equal(back.dataset.targets_ned, mw.dataset.targets_ned)
    assert np.array_equal(back.dataset.type_, mw.dataset.type_)


def test_synthetic_attributes_drawn_from_real_empirical_ranges(ds):
    mw = build_synth_world(spec_by_id("S1"), 0)
    new = mw.dataset
    assert set(np.unique(new.type_)) <= {"chimney", "mound"}
    assert new.height_m.min() >= ds.height_m.min()
    assert new.height_m.max() <= ds.height_m.max()
    assert new.depth_D_m.min() >= ds.depth_D_m.min()
    assert new.depth_D_m.max() <= ds.depth_D_m.max()
```

- [ ] **Step 2: 跑测试,确认失败**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_synth.py -q
```

Expected: FAIL,`ImportError: cannot import name 'build_synth_world'`。

- [ ] **Step 3: 追加实现到 `vrpsim/synth.py`**

在文件顶部 import 区追加:

```python
import os
from dataclasses import replace as _dc_replace
from typing import Tuple

from msim.contracts.config import WorldConfig
from msim.geometry.grid import Grid

from .contracts.config import FieldBuildConfig, mothra_window_config
from .contracts.dataset import MothraDataset
from .contracts.frames import NEDFrame
from .contracts.mission import MissionConfig
from .contracts.synth import MOTHRA_CLUSTERS
from .field import build_probability_field
from .world import MothraWorld, build_mothra_world
```

`__all__` 改为:

```python
__all__ = ["sample_new_targets", "MAX_REJECTION_TRIES", "select_kept_clusters",
           "build_synth_world", "synth_scenario_dir", "SYNTH_WORLD_VERSION"]

SYNTH_WORLD_VERSION = "synth-1"
```

文件末尾追加:

```python
def select_kept_clusters(ds: MothraDataset, keep: Tuple[str, ...]) -> MothraDataset:
    """整簇丢弃:只保留 `keep` 里那几个簇的全部点,顺序不变。

    整簇(而非随机抽点)是刻意的:随机抽会同时打碎簇数与簇内密度,
    两个因子混在一起;整簇丢弃只动簇数,簇内结构保持真实。
    """
    wanted = set()
    for name in keep:
        if name not in MOTHRA_CLUSTERS:
            raise KeyError(f"未知簇名 {name!r}")
        wanted |= set(MOTHRA_CLUSTERS[name])
    mask = np.array([int(w) in wanted for w in ds.waypoint_id], dtype=bool)
    if not mask.any():
        raise ValueError(f"keep={keep} 一个点都没选中")
    return ds.select(mask)


def synth_scenario_dir(spec_id: str, seed: int) -> str:
    """合成场景的落盘目录名。补点场景带 seed,确定性场景不带。"""
    from .contracts.config import DEFAULT_DATA_DIR
    spec = spec_by_id(spec_id)
    leaf = spec_id if spec.n_new_clusters == 0 else f"{spec_id}_seed{seed}"
    return os.path.join(DEFAULT_DATA_DIR, "scenarios", "synth", leaf)


def _extend_dataset(base: MothraDataset, new_xy: np.ndarray,
                    rng: np.random.Generator) -> MothraDataset:
    """把新点接到真实点后面。属性从真实点经验分布有放回抽样。

    ⚠ 真实点的所有字段**原样保留在前 22 行**,新点 waypoint_id 从 23 起。
    `lon`/`lat` 仅供溯源,合成点没有真实经纬度 —— 按最近真实点的值填,
    并在 meta 里标注它们对合成点无溯源意义。
    """
    k = new_xy.shape[0]
    if k == 0:
        return base
    pick = rng.integers(0, base.n, size=k)
    d = np.hypot(new_xy[:, 0:1] - base.targets_ned[:, 0],
                 new_xy[:, 1:2] - base.targets_ned[:, 1])
    nearest = d.argmin(axis=1)
    next_id = int(base.waypoint_id.max()) + 1
    return MothraDataset(
        targets_ned=np.vstack([base.targets_ned, new_xy]).astype(FLOAT),
        depth_D_m=np.concatenate([base.depth_D_m, base.depth_D_m[pick]]),
        height_m=np.concatenate([base.height_m, base.height_m[pick]]),
        type_=np.concatenate([base.type_, base.type_[pick]]),
        name=np.concatenate([base.name, np.array([""] * k, dtype=base.name.dtype)]),
        waypoint_id=np.concatenate([
            base.waypoint_id,
            np.arange(next_id, next_id + k, dtype=np.int32)]),
        sequence_id=np.concatenate([
            base.sequence_id,
            np.arange(next_id, next_id + k, dtype=np.int32)]),
        lon=np.concatenate([base.lon, base.lon[nearest]]),
        lat=np.concatenate([base.lat, base.lat[nearest]]),
    )


def build_synth_world(spec: SynthScenarioSpec, seed: int, *,
                      res_m: float = 1.0) -> MothraWorld:
    """构建一个合成场景的静态世界。与真实场景**同格式**,下游脚本零改动。

    真实 22 点原位锚定 => frame 直接继承 Mothra 的 NED 原点,合成场景在地理上
    就是"Mothra 及其邻域的假想扩展",自洽;只放大 north/east extent。
    """
    rng = np.random.default_rng(seed)
    base = build_mothra_world().dataset

    if spec.keep_clusters is not None:
        ds = select_kept_clusters(base, spec.keep_clusters)
        new_xy = np.zeros((0, 2), dtype=FLOAT)
    else:
        # ⚠ R6:sample_new_targets 返回**三元组** (pts, sizes, new_centres)。
        #   第三元是采样时用的簇中心 —— 采样器真正施加约束的量;拿簇内点均值去
        #   反推会因 σ/√k 的抽样偏差失真(实测 S1 seed=49 偏到 28.37 m)。
        new_xy, _sizes, _centres = sample_new_targets(base.targets_ned, spec, rng)
        ds = _extend_dataset(base, new_xy, rng)

    world = WorldConfig(x_max_m=spec.north_extent_m,
                        y_max_m=spec.east_extent_m, res_m=res_m)
    fb = FieldBuildConfig()
    field = build_probability_field(ds, world, fb)

    # ⚠ 車道间距取**声呐幅宽**(MissionConfig.window_width_m = 100 m),
    #   **不是**场地 East 跨度。spec 3.7:`build_world_for_scenario` 写的是
    #   East 跨度,与运行时口径分叉,导致 01/03 打印的測線数与 04/09 实跑的不符。
    #   新代码不重复这个错。
    swath = MissionConfig().window_width_m
    window = mothra_window_config(50.0, look_back_m=swath, width_m=swath)
    frame = _dc_replace(NEDFrame(), north_extent_m=spec.north_extent_m,
                        east_extent_m=spec.east_extent_m)

    meta = {
        "version": SYNTH_WORLD_VERSION,
        "scenario_id": spec.scenario_id,
        "scenario_label": f"合成场景 {spec.scenario_id}",
        "synth": {
            "seed": int(seed),
            "n_real": int(base.n if spec.keep_clusters is None else ds.n),
            "n_new": int(new_xy.shape[0]),
            "keep_clusters": list(spec.keep_clusters or ()),
            "sample_region_north_m": list(spec.sample_region_north_m),
            "sample_region_east_m": list(spec.sample_region_east_m),
            "note": ("真实点原位锚定于配准后(eff692b)坐标;合成点的 lon/lat "
                     "取自最近真实点,**无溯源意义**,仅为满足 dataset 契约。"),
        },
        "window": {"look_back_m": window.look_back_m, "width_m": window.width_m,
                   "advance_threshold_m": window.advance_threshold_m,
                   "lane_spacing_m": float(swath),
                   "mode": "sliding (D8);lane_spacing = 声呐幅宽,非场地 East 跨度"},
        "n_targets": ds.n,
        "n_chimney": int((ds.type_ == "chimney").sum()),
        "n_mound": int((ds.type_ == "mound").sum()),
        "world": {"x_max_m": world.x_max_m, "y_max_m": world.y_max_m,
                  "res_m": world.res_m, "nx": world.nx, "ny": world.ny},
        "frame": {"origin_utm9n": [frame.origin_easting_m, frame.origin_northing_m],
                  "origin_llh": [frame.origin_lon_deg, frame.origin_lat_deg, 0.0],
                  "epsg_utm": frame.epsg_utm,
                  "axes": "x=North, y=East, z=Down (msim/contracts/types.py)"},
        "field_build": {"bandwidth_m": fb.bandwidth_m, "weight_mode": fb.weight_mode},
        "ned_extent_used_m": {
            "north": [float(ds.targets_ned[:, 0].min()), float(ds.targets_ned[:, 0].max())],
            "east": [float(ds.targets_ned[:, 1].min()), float(ds.targets_ned[:, 1].max())]},
        "depth_D_m_range": [float(ds.depth_D_m.min()), float(ds.depth_D_m.max())],
    }
    return MothraWorld(world=world, grid=Grid(world), frame=frame,
                       dataset=ds, field=field, meta=meta)
```

并在文件顶部 import 区补 `from .contracts.synth import spec_by_id`。

- [ ] **Step 4: 跑测试,确认通过**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_synth.py -q
```

Expected: `26 passed`。**贴出实际输出。**

- [ ] **Step 5: 跑全套,确认无回归**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest -q 2>&1 | tail -5
```

Expected: `363 passed, 1 skipped`(337 + 26)。

- [ ] **Step 6: 提交**

```bash
cd D:/nixingxing/python_ws/Master_research
git add VRPSimulation/vrpsim/synth.py VRPSimulation/tests/test_synth.py
git commit -m "feat(D25): S5 整簇丢弃 + 合成世界构建落盘

S5a=C1+C2+C5(11 点,3 簇,North 跨度 365.33 m = 全集跨度,100% 保留)、
S5b=C2+C5(6 点,2 簇,268.17 m)。
选法由 test_s5_choice_maximises_north_span_among_whole_cluster_subsets 守住:
枚举全部整簇子集,断言所选组合确为'点数达标且 North 跨度最大'者 ——
11 点的四个整簇子集实测 C1+C2+C5 365.33 > C1+C4 335.63 > C2+C3+C5 268.17 > C3+C4 88.06,
取最大者才能避免把'密度降低'与'目标空间非均匀'两个因子混在一起(裁决 R7)。
附带:簇数由此成为干净的序列 S5b(2) -> S5a(3) -> S0(5) -> S1(10)。

meta 的 lane_spacing_m 写声呐幅宽 100 而非场地 East 跨度(spec 3.7 的
既有口径分叉),S3(East=200)在运行时口径下确为 2 車道。"
```

---

## Task 4: `scripts/16_build_synth_scenarios.py` — 构建全部场景

**Files:**
- Create: `VRPSimulation/scripts/16_build_synth_scenarios.py`

**Interfaces:**
- Consumes: Task 3 的 `build_synth_world`、`synth_scenario_dir`、`SYNTH_SCENARIOS`
- Produces: `data/scenarios/synth/<leaf>/world.npz` × 18

- [ ] **Step 1: 写脚本**

照抄 `scripts/01_build_world.py` 的 `_bootstrap` 引导与打印风格。核心:

```python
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
```

- [ ] **Step 2: 运行,确认 18 个实例全部建成**

```bash
cd D:/nixingxing/python_ws/Master_research/VRPSimulation
D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/16_build_synth_scenarios.py
```

Expected: 18 行输出;`S0` 22 点/4.40 密度/1 車道,`S1` 44/8.80/1,`S2` 44/4.40/1,
`S3` 44/4.40/**2**,`S5a` 11/2.20/1,`S5b` 6/1.20/1;**最近邻 min 全部 >= 2.68**;
末行 `共 18 个实例。`。**贴出实际输出。**

- [ ] **Step 3: 提交**

```bash
cd D:/nixingxing/python_ws/Master_research
git add VRPSimulation/scripts/16_build_synth_scenarios.py
git commit -m "feat(D25): 16_build_synth_scenarios.py — 构建 18 个合成场景实例

补点场景 S1/S2/S3 各 5 seed,确定性场景 S0/S5a/S5b 各 1 个。
每个实例落盘后立即 load 回来做逐位比对,不一致当场中止。
打印表里带車道数与最近邻 min,可一眼核对 S3 确为 2 車道、间距守住 2.68 m。"
```

---

## Task 5: `contracts/adaptive.py` — `AdaptiveConfig`

**Files:**
- Create: `VRPSimulation/vrpsim/contracts/adaptive.py`
- Test: `VRPSimulation/tests/test_adaptive.py`

**Interfaces:**
- Consumes: `MissionConfig`
- Produces:
  - `AdaptiveConfig(base: MissionConfig, n_vehicles: int = 1, mode_switch_time_s: float = 100.0)`
  - property 代理:`sim`、`vehicle_speed_mps`、`dwell_time_s`、`dt_s`、`max_mission_time_s`、`window_look_back_m`、`window_width_m`、**`arrive_radius_m`**(注意:`MissionConfig` 里就叫这个,不叫 `arrive_tol_m`)
  - 模式常量 `MODE_SURVEY=0`、`MODE_DESCEND=1`、`MODE_OBSERVE=2`、`MODE_ASCEND=3`、`MODE_RETURN=4`

- [ ] **Step 1: 写失败测试**

新建 `VRPSimulation/tests/test_adaptive.py`:

```python
# -*- coding: utf-8 -*-
"""同质自適応 AUV 基线(D26)的验收测试。"""
import dataclasses

import numpy as np
import pytest

from vrpsim.contracts.adaptive import (MODE_ASCEND, MODE_DESCEND, MODE_OBSERVE,
                                       MODE_RETURN, MODE_SURVEY, AdaptiveConfig)
from vrpsim.contracts.mission import MissionConfig


def test_defaults_are_single_vehicle_and_100s_switch():
    c = AdaptiveConfig()
    assert c.n_vehicles == 1
    assert c.mode_switch_time_s == 100.0


def test_config_does_not_redeclare_any_mission_config_field():
    """"配置相同是结构保证"(D19):本类不许自立 MissionConfig 已有的字段。"""
    mission = {f.name for f in dataclasses.fields(MissionConfig)}
    mine = {f.name for f in dataclasses.fields(AdaptiveConfig)}
    overlap = (mine & mission) - {"base"}
    assert overlap == set(), f"AdaptiveConfig 重复声明了 MissionConfig 的字段:{overlap}"


def test_kinematics_are_proxied_from_base():
    base = MissionConfig(follower_speed_mps=0.7, dwell_time_s=42.0)
    c = AdaptiveConfig(base=base)
    assert c.vehicle_speed_mps == 0.7
    assert c.dwell_time_s == 42.0
    assert c.dt_s == base.dt_s
    assert c.window_width_m == base.window_width_m


def test_rejects_bad_values():
    with pytest.raises(ValueError):
        AdaptiveConfig(n_vehicles=0)
    with pytest.raises(ValueError):
        AdaptiveConfig(mode_switch_time_s=-1.0)


def test_zero_switch_cost_is_allowed_for_sensitivity():
    """切换成本必须可以取 0 —— 那是"不罚"对照,spec 4.5 留的口子。"""
    assert AdaptiveConfig(mode_switch_time_s=0.0).mode_switch_time_s == 0.0


def test_mode_constants_are_distinct():
    modes = (MODE_SURVEY, MODE_DESCEND, MODE_OBSERVE, MODE_ASCEND, MODE_RETURN)
    assert len(set(modes)) == 5
```

- [ ] **Step 2: 跑测试,确认失败**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_adaptive.py -q
```

Expected: FAIL,`ModuleNotFoundError: No module named 'vrpsim.contracts.adaptive'`。

- [ ] **Step 3: 写 `contracts/adaptive.py`**

```python
# -*- coding: utf-8 -*-
"""[第0层][A0 冻结 D26] 同质自適応 AUV 基线的配置契约。

==================================================================
这个基线是干什么的
==================================================================
第 4 类架构:**同一台 AUV 既做探査又做観測**。它与另外三类构成一个 2x2:

                    探査と観測が並行        逐次
    多机异构      (1) 局部VRP(提案)      (2) 二段式全局VRP
    单机/同质     (4) 本基线              --
    多机同质      (3) lawnmower(探査即観測)

    (1)-(2) = 并行 vs 逐次      (1)-(3) = 异构分工 vs 同质全覆盖
    (1)-(4 n=3) = 协作式异构 vs 无协调同质(硬件数相同,均 3 台)
    (4 n=3)-(4 n=1) = 同质编队内部的机数效应

==================================================================
行为
==================================================================
1. 分区:场地 **North** 均分为 n_vehicles 段,目标按 seg_lo <= N < seg_hi 静态归属
2. 测线:每台在自己 North 段内布测线,車道间距 = 声呐幅宽 base.window_width_m
3. 探査:后方滑动窗口揭示目标(复用 windows.py)
   可観測集合 = 归属自己 交 在自己窗口内 交 未観測
4. 触发:该集合非空 => **立即**离线
5. 下潜:原地计 mode_switch_time_s
6. 贪心链:反复前往**当前位置最近**的未観測目标,每个计 base.dwell_time_s
7. 上浮:在最后一个目标处原地计 mode_switch_time_s
8. 返回:回到**当初的离开点**,恢复测线
9. 探査暂停:5-8 全程测线位置冻结、窗口不推进、不揭示新目标
   => 离线期间可観測集合是**冻结**的,贪心链无竞态
10. **无机间通信、无任务交换** —— 这是"同质无协调"基线的定义

第 9 步的依据:侧扫/多波束要求定深定速直线航行才能保证幅宽与数据质量,
机动期间数据不可用。第 8 步"返回离开点"与之同一保守精神:不白赚任何
测线进度,声呐覆盖无缺口。

==================================================================
North 分段而非 East 分带 —— 这不是随意选择
==================================================================
                用于探査的传感器   幅宽    单机能否一次覆盖 East=100 m   自然分区
    (3)         相机(探査即観測)   6.0 m   否,需 17 条测线              East 分带
    (4) 本基线  声呐               100 m   **是,1 条测线**             North 均分

本基线若沿用 East 分带,3 台在 East=100 m 场地上各得 33.3 m 带宽,但每台声呐
幅宽仍是 100 m => **三重冗余覆盖**,且探査时间**不缩短**(每台仍需飞完全长)。
改 North 均分后每台只飞 1/n 的 North 长度,**零冗余、探査时间 /n**。

==================================================================
模式切换成本 100 s 的推导
==================================================================
    声呐探査高度          25 m     人工输入 20-30 m 取中值
    相机観測高度          ~3 m     由已冻结 footprint_lateral_m=6.0 + HFOV 90 度反推
    单程 dh               22 m     导出
    升降速率 v_z          0.2-0.5 m/s   人工输入
    单次切换耗时          44 s(v_z=0.5)- 110 s(v_z=0.2)
    **默认 100 s**        => v_z ~= 0.22 m/s,保守端
    每次绕路              **200 s**(2 次切换)

150 s/次 **不予采用**:那需要 v_z ~= 0.147 m/s,低于人工给定的 0.2 m/s 下限。

⚠ 开角(MBES 120 度)、HFOV(90 度)、升降速率均为**典型值假设**,非本仓库
  实测量。论文须标明为量级推算。
⚠ 只有本基线付这笔成本:(1)(2) 的 Leader/Follower 各自专职、(3) 全程相机,
  切换次数均为 0。**零切换正是异构分工买到的东西**,不是给基线施加的惩罚。
⚠ 垂直航程**不计入** fleet_distance_m(全仓库距离指标均为 2D 水平),
  只体现为时间成本。(1)(2)(3) 无垂直位移 => 该口径对它们无影响。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

from .mission import MissionConfig

__all__ = ["AdaptiveConfig", "MODE_SURVEY", "MODE_DESCEND", "MODE_OBSERVE",
           "MODE_ASCEND", "MODE_RETURN", "MODE_NAMES"]

MODE_SURVEY: int = 0     # 沿测线探査(声呐层)
MODE_DESCEND: int = 1    # 下潜切换,原地计时
MODE_OBSERVE: int = 2    # 相机层,前往/拍摄目标(贪心链)
MODE_ASCEND: int = 3     # 上浮切换,原地计时
MODE_RETURN: int = 4     # 返回离开点

MODE_NAMES = {MODE_SURVEY: "survey", MODE_DESCEND: "descend",
              MODE_OBSERVE: "observe", MODE_ASCEND: "ascend",
              MODE_RETURN: "return"}


@dataclass(frozen=True)
class AdaptiveConfig:
    """同质自適応 AUV 基线的全部输入。"""

    # ⚠ 不要在本类里另加速度、停留时长、窗口尺寸等字段 —— 那会让四个场景的
    #   参数产生第二个真相源,"配置相同"就退化成靠人工同步(同 D19)。
    base: MissionConfig = field(default_factory=MissionConfig)

    # --- 本基线特有 -------------------------------------------------------
    n_vehicles: int = 1              # 默认 1 = 単機架構;本实验另跑 3
    mode_switch_time_s: float = 100.0   # **单次**切换;每次绕路计 2 次

    def __post_init__(self) -> None:
        if self.n_vehicles < 1:
            raise ValueError(f"n_vehicles 须 >=1,收到 {self.n_vehicles}")
        if self.mode_switch_time_s < 0.0:
            raise ValueError(
                f"mode_switch_time_s 须 >=0,收到 {self.mode_switch_time_s}"
                "(0 是合法的:那是'不罚'对照,spec 4.5)")

    # --- 从 base 派生(单一真相源) ---------------------------------------
    @property
    def sim(self):
        return self.base.sim

    @property
    def vehicle_speed_mps(self) -> float:
        """同质机既探又观,水平速度取 Follower 口径(与另外三个场景同一个数)。"""
        return self.base.follower_speed_mps

    @property
    def dwell_time_s(self) -> float:
        return self.base.dwell_time_s

    @property
    def dt_s(self) -> float:
        return self.base.dt_s

    @property
    def max_mission_time_s(self) -> float:
        return self.base.max_mission_time_s

    @property
    def arrive_radius_m(self) -> float:
        """到达容差。⚠ `MissionConfig` 里的真名是 `arrive_radius_m`(**不是** arrive_tol_m),
        默认 **0.0** —— `agents.py` 判到达用 `dist <= max(arrive_radius_m, 1e-9)`,
        即默认要求精确到达。"""
        return self.base.arrive_radius_m

    @property
    def window_look_back_m(self) -> float:
        return self.base.window_look_back_m

    @property
    def window_width_m(self) -> float:
        """= 声呐幅宽。既是窗口横向宽度,也是測線間距。"""
        return self.base.window_width_m

    @property
    def excursion_switch_cost_s(self) -> float:
        """一次完整绕路的切换总代价 = 下潜 + 上浮。"""
        return 2.0 * self.mode_switch_time_s
```

⚠ 字段名已由控制器核实(裁决 R12):`MissionConfig` 有 `window_look_back_m`(100.0)、
`window_width_m`(100.0)、`follower_speed_mps`(0.5)、`dwell_time_s`(10.0)、`dt_s`(0.5)、
`max_mission_time_s`(3600.0)、`sim`;到达容差的真名是 **`arrive_radius_m`(默认 0.0)**,
**不是** `arrive_tol_m`。**不要**在 `AdaptiveConfig` 里新增任何字段。

- [ ] **Step 4: 跑测试,确认通过**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_adaptive.py -q
```

Expected: `6 passed`。**贴出实际输出。**

- [ ] **Step 5: 提交**

```bash
cd D:/nixingxing/python_ws/Master_research
git add VRPSimulation/vrpsim/contracts/adaptive.py VRPSimulation/tests/test_adaptive.py
git commit -m "feat(D26): 同质自適応 AUV 基线的配置契约

AdaptiveConfig 内嵌 MissionConfig,运动学/窗口全部 property 代理,
本类只声明 n_vehicles(默认 1)与 mode_switch_time_s(默认 100 s)。
test_config_does_not_redeclare_any_mission_config_field 用
dataclasses.fields 断言不出现第二个真相源(同 D24 对 TwoPhaseConfig 的守护)。

切换成本 100 s 由已冻结的 footprint 6.0 m 反推相机高度 3 m、
配合人工给定的声呐高度 25 m 与升降速率 0.2-0.5 m/s 导出(区间 44-110 s),
取保守端。150 s 不予采用 —— 需要 0.147 m/s,低于给定下限。"
```

---

## Task 6: `vrpsim/adaptive.py` — `run_adaptive`(N=1)

**Files:**
- Create: `VRPSimulation/vrpsim/adaptive.py`
- Modify: `VRPSimulation/tests/test_adaptive.py`(追加)

**Interfaces:**
- Consumes: Task 5 的 `AdaptiveConfig` 与模式常量
- Produces:
  - `AdaptiveResult`,字段与 `TwoPhaseResult` 平行,**精确清单**:

    | 字段 | 形状 / 类型 | 说明 |
    |---|---|---|
    | `cfg` | `AdaptiveConfig` | |
    | `t_s` | `(T,)` float64 | 时间轴 |
    | `leader_north_m` | `(T, V)` float64 | **每台**测线推进器的 North 坐标。绕路期间**冻结** —— `test_survey_is_paused_during_excursion` 就断言它在非 SURVEY 的相邻两拍逐位不变 |
    | `vehicle_pos` | `(T, V, 2)` float64 | 实际位置 `[x_N, y_E]`;`MODE_SURVEY` 时等于测线位置 |
    | `vehicle_mode` | `(T, V)` int32 | 模式常量 |
    | `vehicle_distance_m` | `(T, V)` float64 | 累计 2D 水平航程 |
    | `visited_count` | `(T,)` int32 | |
    | `visit_time_s` | `(n_targets,)` float64 | 未访问为 nan |
    | `visit_by` | `(n_targets,)` int32 | 未访问为 −1 |
    | `waypoint_ids` | `(n_targets,)` int32 | |
    | `n_excursions` | int | 全部车辆合计的绕路次数 |
    | `switch_time_total_s` | float | 全部车辆合计的切换耗时 |
    | `meta` | dict | 见下 |

    property(口径与 `TwoPhaseResult` 一致):`n_targets`、`visited_mask`、
    `coverage`、`missed_wp_ids`、`per_vehicle_distance_m`(= `vehicle_distance_m[-1]`)、
    `per_vehicle_visits`、`t_finish_s`、`t_complete_s`(未全覆盖为 nan)、`active_mask`
  - `run_adaptive(cfg=None, world=None, *, verbose=False) -> AdaptiveResult`
  - `save_adaptive_result` / `load_adaptive_result`
  - `north_segments(north_extent_m: float, n_vehicles: int) -> List[Tuple[float, float]]`

**实现骨架(每台车一个状态机):**

用 `vrpsim.agents.Leader` 承担测线推进(它已处理 boustrophedon 多車道),
绕路期间**不调用** `leader.step()` —— 那就是"探査暂停",且返回离开点后
Leader 状态天然接续,无需保存/恢复。车辆实际位置在绕路期间单独维护。

```python
class _Vehicle:
    leader: Leader             # 测线推进器(探査模式)
    seg: Tuple[float, float]   # 自己的 North 段 [lo, hi)
    mode: int
    pos: np.ndarray            # 实际位置;MODE_SURVEY 时 == leader.position
    timer_s: float             # 切换剩余计时
    dwell_s: float             # 拍照剩余计时
    target_idx: int            # 当前正前往的目标下标;-1 = 无
    departure: np.ndarray      # 本次绕路的离开点
    distance_m: float
    n_excursions: int
    switch_time_s: float
```

主循环每拍 `dt`:对每台车按 `mode` 分派;`MODE_SURVEY` 下先 `leader.step(dt)`
再算窗口、求可観測集合,非空则转 `MODE_DESCEND` 并记 `departure = leader.position`。

- [ ] **Step 1: 追加失败测试**

```python
# ---------------- Task 6:单机运行 ----------------
from vrpsim.adaptive import AdaptiveResult, north_segments, run_adaptive
from vrpsim.world import build_mothra_world


@pytest.fixture(scope="module")
def mw():
    return build_mothra_world()


FAST = dict(dt_s=0.5, max_mission_time_s=20000.0)
# ⚠ 必须显式抬高时限:MissionConfig 默认 3600 s,而单机自適応在 mothra 上
#   粗估约 3900 s(测线 1000 + dwell 220 + 6 次绕路切换 1200 + 绕路航程 1500),
#   用默认值会让下面多个测试因超时假红。20000 s 是宽松上界,不影响任何数值。


def test_north_segments_partition_without_gap_or_overlap():
    segs = north_segments(500.0, 3)
    assert len(segs) == 3
    assert segs[0][0] == 0.0 and segs[-1][1] == 500.0
    for a, b in zip(segs, segs[1:]):
        assert a[1] == b[0]
    assert north_segments(500.0, 1) == [(0.0, 500.0)]


def test_single_vehicle_covers_everything_and_terminates(mw):
    res = run_adaptive(AdaptiveConfig(base=MissionConfig(**FAST)), mw)
    assert res.coverage == 1.0, f"漏点 {res.missed_wp_ids}"
    assert res.t_finish_s < res.cfg.max_mission_time_s
    assert np.all(res.visit_by == 0)


def test_each_excursion_charges_exactly_two_switches(mw):
    """每次绕路恰好计 2 * mode_switch_time_s。"""
    cfg = AdaptiveConfig(base=MissionConfig(**FAST), mode_switch_time_s=100.0)
    res = run_adaptive(cfg, mw)
    assert res.n_excursions >= 1
    expected = res.n_excursions * 2 * cfg.mode_switch_time_s
    # R14 后该值**精确**成立,不再需要 dt 容差 —— 收紧到 1e-9 以防漂移复发
    assert abs(res.switch_time_total_s - expected) < 1e-9


def test_zero_switch_cost_is_strictly_faster(mw):
    """切换成本 0 的对照必须更快,且绕路次数不变(几何没变)。"""
    base = MissionConfig(**FAST)
    hot = run_adaptive(AdaptiveConfig(base=base, mode_switch_time_s=100.0), mw)
    free = run_adaptive(AdaptiveConfig(base=base, mode_switch_time_s=0.0), mw)
    assert free.switch_time_total_s == 0.0
    assert free.t_finish_s < hot.t_finish_s
    assert free.n_excursions == hot.n_excursions


def test_survey_is_paused_during_excursion(mw):
    """离线期间测线位置冻结:非 MODE_SURVEY 的相邻两拍,leader_north 必须不变。"""
    res = run_adaptive(AdaptiveConfig(base=MissionConfig(**FAST)), mw)
    ln = res.leader_north_m[:, 0]          # (T, V) -> 第 0 台
    md = res.vehicle_mode[:, 0]
    off = (md != MODE_SURVEY)[:-1] & (md != MODE_SURVEY)[1:]
    assert off.any(), "整段仿真里没有出现过绕路 —— 测试没测到东西"
    assert np.allclose(np.diff(ln)[off], 0.0)


def test_returns_to_the_departure_point(mw):
    """MODE_RETURN 结束那一拍的位置必须回到离开点。

    ⚠ `arrive_radius_m` 默认 0.0,而 `_step_towards` 在一步内可达时直接
    `return goal.copy()` ⇒ 位置**精确等于**离开点,`max_return_error_m` 应恰为 0.0。
    这条断言因此是"精确返回",不是"近似返回"。"""
    res = run_adaptive(AdaptiveConfig(base=MissionConfig(**FAST)), mw)
    assert res.meta["max_return_error_m"] <= res.cfg.arrive_radius_m + 1e-9


def test_switch_cost_does_not_enter_distance(mw):
    """垂直升降不计入 2D 水平航程(spec 4.5)。"""
    base = MissionConfig(**FAST)
    hot = run_adaptive(AdaptiveConfig(base=base, mode_switch_time_s=100.0), mw)
    free = run_adaptive(AdaptiveConfig(base=base, mode_switch_time_s=0.0), mw)
    assert np.allclose(hot.per_vehicle_distance_m, free.per_vehicle_distance_m)


def test_result_round_trip(tmp_path, mw):
    from vrpsim.adaptive import load_adaptive_result, save_adaptive_result
    res = run_adaptive(AdaptiveConfig(base=MissionConfig(**FAST)), mw)
    p = str(tmp_path / "adaptive.npz")
    save_adaptive_result(res, p)
    back = load_adaptive_result(p)
    assert np.array_equal(back["visit_time_s"], res.visit_time_s)
```

- [ ] **Step 2: 跑测试,确认失败**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_adaptive.py -q
```

Expected: FAIL,`ModuleNotFoundError: No module named 'vrpsim.adaptive'`。

- [ ] **Step 3: 实现 `vrpsim/adaptive.py`**

状态机主循环(照此实现;逐条对应 `contracts/adaptive.py` 行为规范 1–10):

```python
def north_segments(north_extent_m: float, n_vehicles: int) -> List[Tuple[float, float]]:
    """North 均分成 n 段。最后一段的上界就是场地北界(闭区间,含边界点)。"""
    h = float(north_extent_m) / int(n_vehicles)
    return [(i * h, (i + 1) * h) for i in range(int(n_vehicles))]


def _owns(seg: Tuple[float, float], north_m: float, is_last: bool) -> bool:
    """静态归属谓词:seg_lo <= N < seg_hi;最后一段含北界。

    ⚠ 它与窗口几何**正交** —— 车辆 i 出发时后方窗口会伸进车辆 i-1 的地盘,
      那些目标不归它,在这里被过滤掉,不需要改 windows.py,也不会重复计数。
    """
    lo, hi = seg
    return (lo <= north_m < hi) or (is_last and north_m == hi)


def _step_towards(pos: np.ndarray, goal: np.ndarray, v: float, dt: float
                  ) -> Tuple[np.ndarray, float, bool]:
    """朝 goal 走一拍。返回 (新位置, 本拍走的 2D 水平距离, 是否已到达)。"""
    d = goal - pos
    r = float(np.hypot(d[0], d[1]))
    step = v * dt
    if r <= step or r == 0.0:
        return goal.copy(), r, True
    return pos + d * (step / r), step, False
```

主循环每拍对每台车按 `mode` 分派:

```python
        for i, veh in enumerate(vehicles):
            if veh.mode == MODE_SURVEY:
                if not veh.leader.finished:
                    # ⚠ R13:航程取 Leader 自己的累计值之**差**,不要用 speed*dt。
                    #   Leader.step 内部按折线段裁剪,最后一拍走的可能不足 speed*dt;
                    #   用 speed*dt 会在收尾时多计一小段。
                    _d0 = veh.leader.distance_m
                    veh.leader.step(dt)                       # 规范 2:推进测线
                    veh.distance_m += veh.leader.distance_m - _d0
                veh.pos = veh.leader.position.copy()
                pool = _observable(veh, i)                    # 规范 3
                if pool:
                    veh.departure = veh.pos.copy()            # 规范 4:立即离线
                    veh.mode = MODE_DESCEND
                    veh.timer_s = cfg.mode_switch_time_s
                    veh.n_excursions += 1

            elif veh.mode in (MODE_DESCEND, MODE_ASCEND):
                # 规范 5 / 7:原地计时。**不动位置、不动 leader** => 探査暂停
                #
                # ⚠ R14:只消耗**剩余量** `min(dt, timer_s)`,不要无条件减去整个 dt。
                #   写成"先减整个 dt、再判 <=0"会有两个后果:
                #   (a) mode_switch_time_s=0(spec 4.5 的"不罚"对照)时,timer 一开始
                #       就是 0,却仍会先记 dt 再转态 => switch_time_total_s 变成
                #       2*n_excursions*dt 而非 0,零容差断言数学上不可达;
                #   (b) mode_switch_time_s 不被 dt 整除时,最后一拍会多记一截。
                #   默认 100/0.5=200 恰好整除,把 (b) 盖住了 —— 是巧合,不是正确性。
                #   按下面写法,switch_time_total_s **精确等于**
                #   2 * n_excursions * mode_switch_time_s。
                step_s = min(dt, veh.timer_s)
                veh.timer_s -= step_s
                veh.switch_time_s += step_s
                if veh.timer_s <= 1e-12:
                    veh.mode = (MODE_OBSERVE if veh.mode == MODE_DESCEND
                                else MODE_RETURN)

            elif veh.mode == MODE_OBSERVE:
                # 规范 6:贪心链 —— 反复去**当前位置最近**的未観測目标
                if veh.dwell_s > 0.0:
                    veh.dwell_s -= dt
                    if veh.dwell_s <= 0.0:
                        visit_time[veh.target_idx] = t
                        visit_by[veh.target_idx] = i
                        visited[veh.target_idx] = True
                        veh.target_idx = -1
                    continue
                if veh.target_idx < 0:
                    pool = _observable(veh, i)
                    if not pool:                              # 链走完
                        veh.mode = MODE_ASCEND
                        veh.timer_s = cfg.mode_switch_time_s
                        continue
                    veh.target_idx = min(
                        pool, key=lambda j: float(np.hypot(
                            *(ds.targets_ned[j] - veh.pos))))
                goal = ds.targets_ned[veh.target_idx]
                veh.pos, moved, arrived = _step_towards(
                    veh.pos, goal, cfg.vehicle_speed_mps, dt)
                veh.distance_m += moved
                if arrived:
                    veh.dwell_s = cfg.dwell_time_s

            elif veh.mode == MODE_RETURN:
                # 规范 8:回到**当初的离开点**才恢复测线
                veh.pos, moved, arrived = _step_towards(
                    veh.pos, veh.departure, cfg.vehicle_speed_mps, dt)
                veh.distance_m += moved
                if arrived:
                    max_return_err = max(max_return_err, float(np.hypot(
                        *(veh.pos - veh.departure))))
                    veh.mode = MODE_SURVEY
```

`_observable(veh, i)` = 归属自己(`_owns`)∩ 在自己窗口内(`along_back_m(veh.leader.window(...), xy) <= look_back_m`,
且横向在 `width_m/2` 内)∩ 未観測 的目标下标列表。
⚠ 绕路期间 `veh.leader` 不动 ⇒ 窗口冻结 ⇒ 该集合在链中只会因"被拍掉"而缩小,无竞态。

终止条件:全部车辆 `leader.finished` 且 `mode == MODE_SURVEY` 且无未観測的归属目标,
或 `t > cfg.max_mission_time_s`(后者须在 meta 里记 `timed_out=True`)。

落盘/加载照抄 `vrpsim/twophase.py` 的 `save_twophase_result` / `load_twophase_result`
结构(`np.savez` + `allow_pickle=False`,meta 走 `json.dumps`)。

`meta` 至少含:`max_return_error_m`、`n_excursions_per_vehicle`、
`switch_time_per_vehicle_s`、`mode_switch_time_s`、`n_vehicles`、`timed_out`。

- [ ] **Step 4: 跑测试,确认通过**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_adaptive.py -q
```

Expected: `15 passed`(7 旧 + 8 新)。**贴出实际输出。**
⚠ 旧版计划此处写 14,是在 Task 5 只有 6 条测试时写的;裁决 R13 给 Task 5 加了第 7 条,故为 15。

- [ ] **Step 5: 提交**

```bash
cd D:/nixingxing/python_ws/Master_research
git add VRPSimulation/vrpsim/adaptive.py VRPSimulation/tests/test_adaptive.py
git commit -m "feat(D26): run_adaptive 单机版 — 声呐探査 + 贪心绕路観測

复用 agents.Leader 承担测线推进;绕路期间不调用 leader.step() ——
那就是'探査暂停',返回离开点后 Leader 状态天然接续,无需保存/恢复。

test_survey_is_paused_during_excursion 断言非 SURVEY 的相邻两拍 leader_north
逐位不变;test_each_excursion_charges_exactly_two_switches 断言切换成本
恰为 2 * n_excursions * mode_switch_time_s;
test_switch_cost_does_not_enter_distance 守住'垂直升降不进 2D 航程'。"
```

---

## Task 7: `vrpsim/adaptive.py` — N 台 North 分段

**Files:**
- Modify: `VRPSimulation/vrpsim/adaptive.py`
- Modify: `VRPSimulation/tests/test_adaptive.py`(追加)

**Interfaces:**
- Consumes: Task 6 的 `run_adaptive`、`north_segments`
- Produces: `run_adaptive` 支持 `cfg.n_vehicles > 1`

- [ ] **Step 1: 追加失败测试**

```python
# ---------------- Task 7:N 台 ----------------
def test_three_vehicles_partition_targets_without_gap_or_overlap(mw):
    cfg = AdaptiveConfig(base=MissionConfig(**FAST), n_vehicles=3)
    res = run_adaptive(cfg, mw)
    assert res.coverage == 1.0, f"漏点 {res.missed_wp_ids}"
    assert set(np.unique(res.visit_by)) <= {0, 1, 2}
    # 归属由 North 段唯一决定
    segs = north_segments(mw.world.x_max_m, 3)
    for j, (n, _e) in enumerate(mw.dataset.targets_ned):
        who = int(res.visit_by[j])
        lo, hi = segs[who]
        assert lo <= n < hi or (who == 2 and n == hi)


def test_three_vehicles_finish_sooner_than_one(mw):
    """North 分段 => 探査时间 /3,总时长必须显著短于单机。"""
    base = MissionConfig(**FAST)
    one = run_adaptive(AdaptiveConfig(base=base, n_vehicles=1), mw)
    three = run_adaptive(AdaptiveConfig(base=base, n_vehicles=3), mw)
    assert three.t_finish_s < one.t_finish_s
    assert three.coverage == one.coverage == 1.0


def test_no_coordination_between_vehicles(mw):
    """无协调:每台只観測自己段内的目标,一个都不越界。"""
    cfg = AdaptiveConfig(base=MissionConfig(**FAST), n_vehicles=3)
    res = run_adaptive(cfg, mw)
    segs = north_segments(mw.world.x_max_m, 3)
    for j in range(res.n_targets):
        who = int(res.visit_by[j])
        n = float(mw.dataset.targets_ned[j, 0])
        lo, hi = segs[who]
        assert lo - 1e-9 <= n <= hi + 1e-9


def test_per_vehicle_distance_is_recorded_for_all_three(mw):
    cfg = AdaptiveConfig(base=MissionConfig(**FAST), n_vehicles=3)
    res = run_adaptive(cfg, mw)
    assert res.per_vehicle_distance_m.shape == (3,)
    assert np.all(res.per_vehicle_distance_m > 0.0)
```

- [ ] **Step 2: 跑测试,确认失败**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_adaptive.py -q
```

Expected: 4 个新测试 FAIL。

- [ ] **Step 3: 实现 N 台支持**

每台车:`seg = north_segments(world.x_max_m, n)[i]`;
测线 = 该段内的 boustrophedon(`leader_track` 作用于一个 North 范围为 seg 的
临时 `WorldConfig`,East 跨度不变,車道间距 = `cfg.window_width_m`),
起点 North 偏移 `seg[0]`;
目标归属 = `seg_lo <= target_N < seg_hi`(最后一段闭区间,含北界)。

窗口仍用 `along_back_m <= look_back_m` 判(不改 `windows.py`);
归属谓词与窗口正交 ⇒ 车辆 i 出发时后方窗口虽伸进车辆 i−1 的地盘,
那些目标不归它,自动过滤,无重复计数。

- [ ] **Step 4: 跑测试,确认通过**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_adaptive.py -q
```

Expected: `18 passed`。**贴出实际输出。**

- [ ] **Step 5: 提交**

```bash
cd D:/nixingxing/python_ws/Master_research
git add VRPSimulation/vrpsim/adaptive.py VRPSimulation/tests/test_adaptive.py
git commit -m "feat(D26): run_adaptive 支持 N 台 North 分段

场地 North 均分 n 段,每台一段,目标按 seg_lo <= N < seg_hi 静态归属。
归属谓词与窗口几何正交 => 不改 windows.py:车辆 i 出发时后方窗口虽伸进
车辆 i-1 的地盘,那些目标不归它,自动过滤,无重复计数。

North 分段而非 East 分带:声呐幅宽 100 m 一次覆盖 East=100 全宽,
East 分带会造成 n 重冗余且探査时间不缩短;North 分段零冗余、探査时间 /n。"
```

---

## Task 8: `contracts/metrics.py` — 扩至四方法

**Files:**
- Modify: `VRPSimulation/vrpsim/contracts/metrics.py:113-131, 465-515`
- Modify: `VRPSimulation/tests/test_metrics.py`(追加)

**Interfaces:**
- Consumes: 无
- Produces: `SCENARIO_ADAPTIVE = "adaptive"`;**新增** `ALL_ARMS`(4 元);
  `ALL_SCENARIOS` **保持 3 元不变**

> ### ⚠ 控制器裁决 R1(优先于本任务下文的任何相反写法)
>
> 本任务**不得**把 `ALL_SCENARIOS` 由 3 扩到 4。实测该符号是**三方法表的载荷**:
> `scripts/09_compare_methods.py:500,517,724,751`、`tests/test_report.py:74,87,98`、
> `tests/test_metrics.py:393,405` 都用它驱动三方法表。扩容会让三方法表多出一个
> 无数据的 adaptive 列,并因均衡族不再"适用于全部四方"而把整族挤出三方法表 ——
> 违反全局约束「不改 ①②③ 的数值行为」。
>
> 正确做法:
> - `ALL_SCENARIOS` 保持 `(vrp, twophase, lawnmower)` **3 元**
> - 新增 `ALL_ARMS = ALL_SCENARIOS + (SCENARIO_ADAPTIVE,)` **4 元**
> - `MetricSpec.applies_to` 的**默认值改为 `ALL_ARMS`** ⇒ 默认指标四方通用
> - 均衡族显式 `applies_to=(SCENARIO_VRP, SCENARIO_TWOPHASE, SCENARIO_LAWNMOWER)`
> - ⇒ `metrics_for(*ALL_SCENARIOS)`(3 参)行为**逐位不变**,均衡族仍在三方法表内
> - `17_compare_arms.py`(Task 9)用 `ALL_ARMS`

- [ ] **Step 1: 追加失败测试到 `tests/test_metrics.py`**

```python
# ---------------- D27:四方法扩展 ----------------
def test_adaptive_scenario_is_registered():
    from vrpsim.contracts.metrics import (ALL_ARMS, ALL_SCENARIOS,
                                          SCENARIO_ADAPTIVE, SCENARIO_NAMES,
                                          SCENARIO_NAMES_EN)
    assert SCENARIO_ADAPTIVE == "adaptive"
    assert len(ALL_ARMS) == 4 and SCENARIO_ADAPTIVE in ALL_ARMS
    assert SCENARIO_ADAPTIVE in SCENARIO_NAMES
    assert SCENARIO_ADAPTIVE in SCENARIO_NAMES_EN
    # R1:三方法表的载荷符号必须原样 3 元,否则 09/report 的表会静默变形
    assert ALL_SCENARIOS == ("vrp", "twophase", "lawnmower")


def test_all_scenarios_stays_three_and_keeps_balance_family():
    """R1 的核心守护:三方法表的列集合不因扩展而改变。"""
    from vrpsim.contracts.metrics import ALL_SCENARIOS, metrics_for
    keys = {m.key for m in metrics_for(*ALL_SCENARIOS)}
    for k in ("jain_fairness", "jain_fairness_time",
              "load_imbalance_distance_frac", "load_imbalance_time_frac"):
        assert k in keys, f"{k} 被挤出了三方法表 —— ALL_SCENARIOS 被扩容了"


def test_balance_family_structurally_excluded_from_adaptive():
    """均衡族对 N=1 无意义 => applies_to 必须排除 adaptive(同 time_efficiency 的挡法)。"""
    from vrpsim.contracts.metrics import METRIC_BY_KEY, SCENARIO_ADAPTIVE
    for key in ("jain_fairness", "jain_fairness_time",
                "load_imbalance_distance_frac", "load_imbalance_time_frac"):
        assert SCENARIO_ADAPTIVE not in METRIC_BY_KEY[key].applies_to, \
            f"{key} 不应出现在单机的表里"


def test_core_metrics_still_apply_to_adaptive():
    from vrpsim.contracts.metrics import METRIC_BY_KEY, SCENARIO_ADAPTIVE
    for key in ("t_per_target_s", "t_complete_s", "fleet_distance_m"):
        assert SCENARIO_ADAPTIVE in METRIC_BY_KEY[key].applies_to


def test_metrics_for_four_methods_excludes_balance_and_time_efficiency():
    from vrpsim.contracts.metrics import ALL_ARMS, metrics_for
    keys = {m.key for m in metrics_for(*ALL_ARMS)}
    assert "t_per_target_s" in keys
    assert "time_efficiency" not in keys
    assert "load_imbalance_time_frac" not in keys


def test_three_method_table_is_unchanged_by_the_extension():
    """扩到四方法不得改变原三方法表的列集合(不破坏已发布结果)。"""
    from vrpsim.contracts.metrics import (SCENARIO_LAWNMOWER, SCENARIO_TWOPHASE,
                                          SCENARIO_VRP, metrics_for)
    keys = {m.key for m in metrics_for(SCENARIO_VRP, SCENARIO_TWOPHASE,
                                       SCENARIO_LAWNMOWER)}
    assert "load_imbalance_time_frac" in keys
    assert "time_efficiency" not in keys
```

- [ ] **Step 2: 跑测试,确认失败**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_metrics.py -q
```

Expected: FAIL,`ImportError: cannot import name 'SCENARIO_ADAPTIVE'`。

- [ ] **Step 3: 改 `contracts/metrics.py`**

第 113–131 行区块改为(保持既有三行不动,只追加):

```python
SCENARIO_VRP = "vrp"              # 本文提案:局部VRP(探査と観測が**並行**)
SCENARIO_TWOPHASE = "twophase"    # 対照1:二段式全局VRP(**逐次**)
SCENARIO_LAWNMOWER = "lawnmower"  # 対照2:従来の全覆盖 lawnmower
SCENARIO_ADAPTIVE = "adaptive"    # 対照3:同質自適応 AUV x N(D26,默认 N=1)
# ⚠ R1:ALL_SCENARIOS 保持 3 元 —— 它是**三方法表**的载荷符号
#   (09_compare_methods.py / report.py / test_report.py 都用它驱动那张表)。
#   第 4 类方法走 ALL_ARMS,不动这个名字。
ALL_SCENARIOS = (SCENARIO_VRP, SCENARIO_TWOPHASE, SCENARIO_LAWNMOWER)
ALL_ARMS = ALL_SCENARIOS + (SCENARIO_ADAPTIVE,)

SCENARIO_NAMES = {
    SCENARIO_VRP: "局部VRP(提案)",
    SCENARIO_TWOPHASE: "二段式全局VRP",
    SCENARIO_LAWNMOWER: "lawnmower",
    SCENARIO_ADAPTIVE: "同質自適応",
}

SCENARIO_NAMES_EN = {
    SCENARIO_VRP: "Local VRP (proposed)",
    SCENARIO_TWOPHASE: "Two-phase global VRP",
    SCENARIO_LAWNMOWER: "Lawnmower",
    SCENARIO_ADAPTIVE: "Homogeneous adaptive",
}
```

**`MetricSpec.applies_to` 的默认值(约第 180 行)改为 `ALL_ARMS`**:

```python
    # 这个指标在哪些方法的表里出现(D19 / D27)。默认**四方**通用。
    # ⚠ 默认是 ALL_ARMS 而非 ALL_SCENARIOS:后者是三方法表的载荷符号,
    #   保持 3 元不动(R1)。收窄 applies_to 是**结构性地**防止口径滥用,
    #   不是排版偏好 —— 例如 `time_efficiency*` 的分子本身就是一次全局 VRP
    #   的解,放进三方法表会让「全局VRP方法」按构造得 1.0,是循环论证。
    applies_to: Tuple[str, ...] = ALL_ARMS
```

均衡族(`jain_fairness`、`jain_fairness_time`、`load_imbalance_distance_frac`、
`load_imbalance_time_frac`,约在 465–515 行)四条各加一行:

```python
        applies_to=(SCENARIO_VRP, SCENARIO_TWOPHASE, SCENARIO_LAWNMOWER)),
```

并在文件头的说明里追加一段:

```
**均衡族不进单机的表**:`jain_fairness*` 与 `load_imbalance_*` 的
`applies_to` 排除了 `adaptive`。N=1 时"机间均衡"无定义;N=3 时它在技术上
可算(三台确有各自航程),但与另外三个场景"均衡是被优化的目标"语义不同 ——
同質自適応 的均衡纯由 North 均分几何决定,没有任何优化。统一排除,
避免读者把它误读成"第 4 类方法的均衡算法更好"。挡法与 `time_efficiency*`
被挡在三方法表外完全相同,不新造机制。
```

- [ ] **Step 4: 跑测试,确认通过**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest tests/test_metrics.py -q
```

Expected: 全绿,含 5 个新测试。**贴出实际输出。**

- [ ] **Step 5: 跑全套,确认三方法既有结果不受影响**

```bash
D:/nixingxing/Anaconda/envs/auv_py310/python.exe -m pytest -q 2>&1 | tail -5
```

Expected: **`391 passed, 1 skipped`**(改动前基线 385 + 本任务 6)
⚠ 计划里的累计基线数字曾多次过时(裁决往前面任务追加过测试)。
**以实测为准,不以此处数字为准** —— 若不符,先 `git stash` 验一下改动前的真实基线,
再判断是基线过时还是本任务出了问题。**任何情况下都不许改测试期望值去凑。**。若 `test_compare_methods.py` / `test_report.py`
因列数变化而红,说明扩展泄漏到了三方法表 —— **回到 Step 3 修 `applies_to`,
不要改那些测试的期望值。**

- [ ] **Step 6: 提交**

```bash
cd D:/nixingxing/python_ws/Master_research
git add VRPSimulation/vrpsim/contracts/metrics.py VRPSimulation/tests/test_metrics.py
git commit -m "feat(D27): 指标契约由三方法扩至四方法

新增 SCENARIO_ADAPTIVE。均衡族(jain_fairness*/load_imbalance_*)的
applies_to 排除 adaptive —— N=1 时无定义,N=3 时虽可算但纯由 North 均分
几何决定、没有优化,与另三法'均衡是被优化目标'语义不同,统一排除以免
被误读成'第4类方法均衡更好'。挡法与 time_efficiency* 完全相同,不新造机制。

test_three_method_table_is_unchanged_by_the_extension 守住扩展不泄漏到
原三方法表,已发布结果不受影响。"
```

---

## Task 9: `scripts/17_compare_arms.py` — 五臂对比

**Files:**
- Create: `VRPSimulation/scripts/17_compare_arms.py`

**Interfaces:**
- Consumes: `run_mission`、`run_twophase`、`run_lawnmower`、`run_adaptive`、`vrpsim.report`
- Produces: `logs/arms/<scenario>_seed<k>/arms_compare.{csv,md}`

**五臂:** `vrp` / `twophase` / `lawnmower` / `adaptive_n1` / `adaptive_n3`。
后两臂在 `report` 里都登记为 `SCENARIO_ADAPTIVE`(同一套 `applies_to`),
用行标签区分 `n=1` / `n=3`。

- [ ] **Step 0(裁决 R18):先给 `AdaptiveResult` 补 `duty_frac` 与 `summary()`**

⚠ 派发前核实发现:`MissionResult` / `TwoPhaseResult` / `LawnmowerResult` **都有** `summary()`,
`report.py` 的出表函数吃的就是它产出的字典;但 `AdaptiveResult` **没有**,也没有 `duty_frac`。
不补,本任务第一步就会撞墙。这是计划在 Task 6 的字段清单里漏掉的。

在 `VRPSimulation/vrpsim/adaptive.py` 的 `AdaptiveResult` 上补两个方法:

**(a) `duty_frac(mode)`** —— 按模式统计占 `active_mask` 的比例,写法对齐
`twophase.py::TwoPhaseResult.duty_frac`(那边按 `STATUS_*`,这边按 `MODE_*`)。

**(b) `summary()`** —— 返回 `Dict[str, Any]`,`"scenario"` 取 `SCENARIO_ADAPTIVE`。
键集合照 `TwoPhaseResult.summary()`,但**按下表处理三处差异**:

| 键 | 第 4 类的取法 | 理由 |
|---|---|---|
| `duty_transit_frac` | `MODE_SURVEY` + `MODE_OBSERVE`(移动中)+ `MODE_RETURN` | 都是在水平移动 |
| `duty_dwell_frac` | `MODE_OBSERVE`(拍照计时中) | 与另三类同义 |
| **`duty_switch_frac`** | **`MODE_DESCEND` + `MODE_ASCEND`** | **第 4 类独有的第四个状态**。⚠ 不许把它并进 `idle`(它不是闲着)或 `dwell`(它不是在拍) |
| `duty_idle_frac` | 其余(应≈0) | 第 4 类几乎总在做事 |
| `duty_productive_frac` | `1 - duty_idle_frac` | 切换算"必要工作",计入 productive |
| `leader_hold_frac` | `0.0` | 没有队友要等 |
| 均衡族四键 | **不产出** | 已由 D27/R1 用 `applies_to` 结构性排除;`report.py` 的 `fmt_metric(spec, None)` 会渲染成 `—` |
| `n_comm_messages` | `0` | 机间无通信,**真的是 0 不是"不适用"**(同二段式的口径注释) |

并补三个**第 4 类专属诊断键**(不进跨方法表,供本方法自己的报告用):
`n_excursions`、`switch_time_total_s`、`mode_switch_time_s`。

⚠ `duty_transit + duty_dwell + duty_switch + duty_idle` 应当 ≈ 1.0,请在实现里
用一句断言或注释把这条不变量写明。

- [ ] **Step 1: 写脚本**

照抄 `scripts/09_compare_methods.py` 的骨架(`_bootstrap`、argparse、
`--scenario`、`--no-figure`、`--logs-dir`、`--data-dir`、复现命令生成器),
把方法列表由 3 改 5。新增参数:

```python
ap.add_argument("--max-time", type=float, default=40000.0,
                help="仿真时限。09 用的 8000 对合成场景不够:S2 是 10 ha,"
                     "lawnmower 粗估 12000 s 以上")
ap.add_argument("--synth", action="store_true",
                help="从 data/scenarios/synth/ 读合成场景(而非真实场景 registry)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--adaptive-n", type=int, nargs="*", default=[1, 3],
                help="同质自適応 的机数,默认两档都跑")
ap.add_argument("--mode-switch-time", type=float, default=100.0)
```

⚠ 复现命令生成器**必须**吐出 `--mode-switch-time` 与 `--adaptive-n`
(同 D24 的教训:由实际用的参数生成,不手写,漏一个就漂移)。

- [ ] **Step 2: 单场景冒烟**

```bash
cd D:/nixingxing/python_ws/Master_research/VRPSimulation
D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/17_compare_arms.py \
  --synth --scenario S0 --seed 0 --no-figure
```

Expected: 五行方法、覆盖率全 100%、无"超时未终止"。**贴出实际输出。**

- [ ] **Step 3: 提交**

```bash
cd D:/nixingxing/python_ws/Master_research
git add VRPSimulation/scripts/17_compare_arms.py
git commit -m "feat: 17_compare_arms.py — 五臂对比脚本

vrp / twophase / lawnmower / adaptive_n1 / adaptive_n3。
后两臂在 metrics 里同为 SCENARIO_ADAPTIVE,用行标签区分机数。
复现命令生成器吐出 --mode-switch-time 与 --adaptive-n(D24 的教训:
由实际用的参数生成,不手写)。"
```

---

## Task 10: 跑满 18 实例 × 5 臂并出报告

**Files:**
- Create: `VRPSimulation/scripts/18_summarise_arms.py`
- Create: `VRPSimulation/logs/arms_summary.md`

- [ ] **Step 1: 全量运行**

```bash
cd D:/nixingxing/python_ws/Master_research/VRPSimulation
for S in S0 S5a S5b; do
  D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/17_compare_arms.py \
    --synth --scenario $S --seed 0 --no-figure
done
for S in S1 S2 S3; do
  for K in 0 1 2 3 4; do
    D:/nixingxing/Anaconda/envs/auv_py310/python.exe scripts/17_compare_arms.py \
      --synth --scenario $S --seed $K --no-figure
  done
done
```

Expected: 18 次全部自然终止、覆盖率 100%。预估 25–35 分钟。

- [ ] **Step 2: 写 `18_summarise_arms.py` 并出汇总**

横向拼接 18 个实例 × 5 臂,**不重算任何指标**(照 `11_compare_all_scenarios.py` 的原则)。
S1/S2/S3 报 5 seed 的**均值 ± std**(同 D20 口径);S0/S5a/S5b 是确定性单实例,
**不报 std**,表里显式标注 "—"。

- [ ] **Step 3: 核对三条单因子对比**

在 `logs/arms_summary.md` 中显式给出:

- 密度轴 S5b → S5a → S0 → S1 的 `t_per_target_s`
- 场地规模轴 S0 → S2
- **形状/車道数轴 S2 vs S3**(面积/点数/密度全同,只有車道数 1 vs 2)

- [ ] **Step 4: 提交**

```bash
cd D:/nixingxing/python_ws/Master_research
git add VRPSimulation/scripts/18_summarise_arms.py VRPSimulation/logs/arms_summary.md
git commit -m "results: 四架构 x 六场景(18 实例)五臂对比汇总"
```

---

## 完成后的收尾(需人工裁决,不自行执行)

- 把 spec 的 §3(D25)、§2.3+§4(D26)、§5(D27)写入 `vrpsim/contracts/DECISIONS.md`
- `Comparasion_0825.md` 的 mothra 行已过期(配准),是否重跑七场景
- `numerical-sim` 分支是否合回 `main` / 推送远程
