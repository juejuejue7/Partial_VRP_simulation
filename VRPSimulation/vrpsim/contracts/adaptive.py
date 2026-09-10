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
        if abs(self.base.leader_speed_mps - self.base.follower_speed_mps) > 1e-9:
            # 第 4 类架构是**同一台**同质 AUV 既探又观 => 它只有一个速度。
            # 但 `agents.Leader.step()` 内部写死用 `leader_speed_mps` 推进测线,
            # 而绕路阶段用 `vehicle_speed_mps`( = follower_speed_mps)。
            # 两者不等时,同一台车会沿测线一个速度、绕路另一个速度 —— 物理上说不通,
            # 且不会报错,只会让结果静默偏掉。故在此当场拒绝。
            raise ValueError(
                f"同质自適応 AUV 只有一个速度,但 leader_speed_mps="
                f"{self.base.leader_speed_mps} != follower_speed_mps="
                f"{self.base.follower_speed_mps}。"
                "本架构下两者必须相等(D16 已定 0.5/0.5 等速)。")

    # --- 从 base 派生(单一真相源) ---------------------------------------
    @property
    def sim(self):
        return self.base.sim

    @property
    def vehicle_speed_mps(self) -> float:
        """同质机既探又观,水平速度取 Follower 口径(与另外三个场景同一个数)。

        ⚠ `__post_init__` 强制 `leader_speed_mps == follower_speed_mps`:
        `agents.Leader.step()` 写死用 `leader_speed_mps` 推进测线,而绕路阶段
        用本属性。同一台车不能有两个速度,故两者必须相等。
        """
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
