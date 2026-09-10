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
    "MOTHRA_MIN_CLUSTER_CENTER_SEP_M", "CLUSTER_CENTER_MARGIN_SIGMA",
    "SynthScenarioSpec", "SYNTH_SCENARIOS", "spec_by_id",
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
                      keep_clusters=("C1", "C2", "C5")),   # 11 点,3 簇,North 跨度 365.33 m = 全集跨度(裁决 R7)
    SynthScenarioSpec("S5b", 500.0, 100.0, 0, (0.0, 500.0), (0.0, 100.0),
                      keep_clusters=("C2", "C5")),   # 6 点,North 跨度 268.2 m
)


def spec_by_id(scenario_id: str) -> SynthScenarioSpec:
    for s in SYNTH_SCENARIOS:
        if s.scenario_id == scenario_id:
            return s
    raise KeyError(f"未知合成场景 {scenario_id!r};"
                   f"合法值 {[s.scenario_id for s in SYNTH_SCENARIOS]}")
