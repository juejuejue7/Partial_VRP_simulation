# -*- coding: utf-8 -*-
"""[第3层] 同质自適応 AUV 基线(D26)—— 单机声呐探査 + 相机観測状态机。

架构与规格见 `contracts/adaptive.py` 模块 docstring(第 4 类架构:同一台 AUV
既做探査又做観測)。本文件只实现运行时状态机与结果落盘,不重新定义任何行为
口径 —— 口径全部来自 `AdaptiveConfig` 的属性(与另外三个场景共用同一份
`MissionConfig`)。

主循环:`vrpsim.agents.Leader` 承担测线推进(探査模式)。一台车任一时刻处于
`MODE_SURVEY / MODE_DESCEND / MODE_OBSERVE / MODE_ASCEND / MODE_RETURN` 之一;
绕路期间(非 MODE_SURVEY)**不调用** `leader.step()` —— 那就是"探査暂停",
Leader 内部状态天然冻结,返回离开点后无缝接续测线,不需要保存/恢复。

Task 7 起支持 `n_vehicles > 1`:场地 North 均分 n 段,每台车只在**自己的段内**
布测线(`_segment_track`,对 `leader_track` 的临时 `WorldConfig` 包装),
起点即为该段的 North 下界 —— 不是全场测线的一截。`north_segments`/`_owns`
提供静态归属谓词,与测线几何**正交**:车辆 i 出发时它的后方窗口会伸进车辆
i-1 的地盘,但那些目标按坐标不归它,在 `_observable` 里被过滤掉,不需要改
`windows.py`,也不会重复计数。N=1 时 `seg == (0, north_extent)`,
`_segment_track` 退化为整场测线,与其它三个场景的
`leader_track(mw.world, ...)` 用法逐位相同。
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from msim.contracts.config import WorldConfig
from msim.contracts.types import FLOAT
from msim.geometry.window import window_contains_world

from .agents import Leader
from .contracts.adaptive import (MODE_ASCEND, MODE_DESCEND, MODE_OBSERVE,
                                 MODE_RETURN, MODE_SURVEY, AdaptiveConfig)
from .contracts.config import mothra_window_config
from .contracts.metrics import SCENARIO_ADAPTIVE
from .windows import leader_track
from .world import MothraWorld, build_mothra_world

__all__ = ["AdaptiveResult", "run_adaptive", "save_adaptive_result",
          "load_adaptive_result", "north_segments"]


# ======================================================================
# 几何 / 运动学辅助(按任务简报给定的实现,逐式照抄)
# ======================================================================
def north_segments(north_extent_m: float, n_vehicles: int) -> List[Tuple[float, float]]:
    """North 均分成 n 段。最后一段的上界就是场地北界(闭区间,含边界点)。"""
    h = float(north_extent_m) / int(n_vehicles)
    return [(i * h, (i + 1) * h) for i in range(int(n_vehicles))]


def _segment_track(world: Any, seg: Tuple[float, float],
                   lane_spacing_m: float) -> List[np.ndarray]:
    """一台车**自己 North 段内**的独立测线,起点为该段的 North 下界。

    `leader_track`(=`lawnmower_waypoints`)写死从 North=0 起对整个
    `world.x_max_m` 布线,没有"从某个 North 偏移起布线"的参数。这里改用一个
    North 跨度等于本段高度(`seg` 的 hi-lo)、East 跨度不变的临时
    `WorldConfig` 生成"段内从 0 起"的测线,再整体平移 `seg[0]` —— 等价于
    "在段内独立布线,再搬到场地里的实际位置",不改 `windows.py` 任何行为。
    """
    lo, hi = seg
    seg_world = WorldConfig(x_max_m=hi - lo, y_max_m=world.y_max_m, res_m=world.res_m)
    offset = np.array([lo, 0.0], dtype=FLOAT)
    return [p + offset for p in leader_track(seg_world, lane_spacing_m)]


def _owns(seg: Tuple[float, float], north_m: float, is_last: bool) -> bool:
    """静态归属谓词:seg_lo <= N < seg_hi;最后一段含北界。

    ⚠ 它与窗口几何**正交** —— 车辆 i 出发时后方窗口会伸进车辆 i-1 的地盘,
      那些目标不归它,在这里被过滤掉,不需要改 windows.py,也不会重复计数。
    """
    lo, hi = seg
    return (lo <= north_m < hi) or (is_last and north_m == hi)


def _complete_observation(veh: "_Vehicle", i: int, t: float,
                          visit_time: np.ndarray, visit_by: np.ndarray,
                          visited: List[bool]) -> None:
    """标记 `veh` 当前正在観測的目标(`veh.target_idx`)为完成(R16 抽出的公共路径)。

    ⚠ R16:此前"完成観测"只写在 dwell 计时**归零**那一支(`if veh.dwell_s > 0.0`
      分支内部)。`dwell_time_s == 0` 时到达那一拍直接把 `veh.dwell_s` 设成
      0.0,`if veh.dwell_s > 0.0` 恒假 => 这条分支永远进不去,标记完成的代码
      路径无法触达,22 个目标一个都标不了、覆盖率卡在 0%。与 R14 的
      `timer_s` 是同一种 off-by-one。调用方须在"到达且 dwell_s<=0"当拍
      **直接**调用本函数,不能只指望 dwell 分支的递减来触发。
    """
    j = veh.target_idx
    visit_time[j] = t
    visit_by[j] = i
    visited[j] = True
    veh.target_idx = -1


def _step_towards(pos: np.ndarray, goal: np.ndarray, v: float, dt: float
                  ) -> Tuple[np.ndarray, float, bool]:
    """朝 goal 走一拍。返回 (新位置, 本拍走的 2D 水平距离, 是否已到达)。"""
    d = goal - pos
    r = float(np.hypot(d[0], d[1]))
    step = v * dt
    if r <= step or r == 0.0:
        return goal.copy(), r, True
    return pos + d * (step / r), step, False


# ======================================================================
# 单台车的运行时状态(骨架见任务简报)
# ======================================================================
@dataclass
class _Vehicle:
    """单台自適応 AUV 的运行时状态。`pos` 在构造后由调用方设为 `leader.position`。"""
    leader: Leader             # 测线推进器(探査模式)
    seg: Tuple[float, float]   # 自己的 North 段 [lo, hi)
    is_last: bool              # 是否是最后一段(含北界)
    mode: int = MODE_SURVEY
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=FLOAT))
    timer_s: float = 0.0       # 切换剩余计时
    dwell_s: float = 0.0       # 拍照剩余计时
    target_idx: int = -1       # 当前正前往的目标下标;-1 = 无
    departure: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=FLOAT))
    distance_m: float = 0.0
    n_excursions: int = 0
    switch_time_s: float = 0.0


# ======================================================================
# 结果
# ======================================================================
@dataclass
class AdaptiveResult:
    """一次同质自適応 AUV 基线仿真的产物。字段命名与 `TwoPhaseResult` 平行。"""
    cfg: AdaptiveConfig
    t_s: np.ndarray                      # (T,)
    leader_north_m: np.ndarray           # (T,V) 每台测线推进器的 North 坐标;绕路期间冻结
    vehicle_pos: np.ndarray              # (T,V,2) [x_N, y_E];MODE_SURVEY 时等于测线位置
    vehicle_mode: np.ndarray             # (T,V) int32,模式常量
    vehicle_distance_m: np.ndarray       # (T,V) 累计 2D 水平航程
    visited_count: np.ndarray            # (T,)
    visit_time_s: np.ndarray             # (n_targets,) 完成観测的时刻;未访问为 nan
    visit_by: np.ndarray                 # (n_targets,) 由哪台车観测;未访问 -1
    waypoint_ids: np.ndarray             # (n_targets,)
    n_excursions: int                    # 全部车辆合计的绕路次数
    switch_time_total_s: float           # 全部车辆合计的切换耗时
    meta: Dict[str, Any] = field(default_factory=dict)

    # --- 与另外两个场景平行的口径 ----------------------------------------
    @property
    def n_targets(self) -> int:
        return int(self.waypoint_ids.size)

    @property
    def visited_mask(self) -> np.ndarray:
        return ~np.isnan(self.visit_time_s)

    @property
    def coverage(self) -> float:
        return float(self.visited_mask.mean()) if self.n_targets else 0.0

    @property
    def missed_wp_ids(self) -> List[int]:
        return [int(w) for w in self.waypoint_ids[~self.visited_mask]]

    @property
    def per_vehicle_distance_m(self) -> np.ndarray:
        return self.vehicle_distance_m[-1]

    @property
    def per_vehicle_visits(self) -> np.ndarray:
        return np.asarray([int((self.visit_by == i).sum())
                           for i in range(self.cfg.n_vehicles)], dtype=int)

    @property
    def t_finish_s(self) -> float:
        """**実測**终了时刻 = 时间线记录到的最后一拍。

        本场景没有二段式那样的"阶段边界" —— 终止判据(全部车辆归位测线、
        走完、且无未観測的归属目标)本身就定义了收工时刻,时间线最后一行
        正是判据刚好成立的那一拍,故直接取 `t_s[-1]`,不需要另存一个
        `t_survey_s` 之类的分量。
        """
        return float(self.t_s[-1]) if self.t_s.size else 0.0

    @property
    def t_complete_s(self) -> float:
        """任务**完成**时刻 = 全覆盖前提下的 `t_finish_s`;未全覆盖为 nan。"""
        if self.coverage < 1.0:
            return float("nan")
        return self.t_finish_s

    @property
    def active_mask(self) -> np.ndarray:
        """稼働率一类指标的**有効区間**:t <= t_finish_s(与另外两个场景同一口径)。"""
        tf = self.t_finish_s
        if not np.isfinite(tf):
            return np.ones_like(self.t_s, dtype=bool)
        return self.t_s <= tf + 1e-9

    def duty_frac(self, mode: int) -> float:
        """按模式统计占 `active_mask` 的比例。写法对齐
        `twophase.py::TwoPhaseResult.duty_frac` —— 那边按 `STATUS_*`(全队共用
        的状态机),这边按 `MODE_*`(第 4 类专属的 5 态状态机)。"""
        m = self.vehicle_mode[self.active_mask]
        return float((m == int(mode)).mean()) if m.size else 0.0

    @property
    def busy_time_s(self) -> np.ndarray:
        """各机稼働時間 (V,) = **该机自己最后一次做事的时刻**。

        ⚠ R26 更正。本场景**没有** IDLE 态 —— `MODE_SURVEY/DESCEND/OBSERVE/
        ASCEND/RETURN` 五者穷举了全部状态,所以"非 IDLE 的拍数"这条另外两个
        场景用的口径在这里直接用会给出**全队逐位相同的任务全长**,
        `load_imbalance_time_frac` 于是结构性地恒为 0.0 ——
        读起来像"完美均衡",实际上只是量错了东西:先扫完自己 North 段的机
        会停在 `MODE_SURVEY` 上不动(`leader.finished` 为真 ⇒ 主循环里
        `if not veh.leader.finished` 拦住,既不推进测线也不产生位移),
        那段时间它就是在**空转**,只是没有一个叫 IDLE 的模式号记录它。

        ⇒ 口径:第 i 台的稼働時間 = **它最后一次"做了事"的时刻**,其中"做了事"
        取『不在 `MODE_SURVEY`(即在下潜/観測/上浮/返航)』**或**『本拍累计航程
        有增量』。这两项都是从落盘记录数组(`vehicle_mode` / `vehicle_distance_m`)
        逐拍读出的**确定量,不是估计**;它与另外两个场景"扣掉干等的时间"
        在语义上一致,故可以与它们并排进同一张表。

        ⚠ 最慢那一台的值按定义等于任务终了时刻 —— 任务正是在最后一台做完时结束,
        所以 `max_busy_time_s` 相对旧口径**几乎不变**(差一个 dt 量级);
        变的是 min,也正是均衡族要看的那一端。
        """
        t = self.t_s
        if t.size == 0:
            return np.zeros(int(self.cfg.n_vehicles), dtype=FLOAT)
        d = self.vehicle_distance_m
        moved = np.zeros_like(d, dtype=bool)
        moved[1:] = np.diff(d, axis=0) > 1e-9
        working = (self.vehicle_mode != MODE_SURVEY) | moved
        act = self.active_mask
        out = np.zeros(working.shape[1], dtype=FLOAT)
        for v in range(working.shape[1]):
            idx = np.where(working[:, v] & act)[0]
            out[v] = float(t[idx[-1]]) if idx.size else 0.0
        return out

    def summary(self) -> Dict[str, Any]:
        """键集合照 `TwoPhaseResult.summary()`(D26/R18 裁决),三处差异:

        ① 稼働率四项 + `duty_switch_frac`(第 4 类独有的第四态)按 `MODE_*`
           重新归类(见下);② 均衡族四键(`jain_fairness*` / `load_imbalance_*`)
           结构性不产出 —— N=1 无"机间均衡"定义,已由 `applies_to` 排除 `adaptive`
           (D27/R1),这里不调用 `metrics_util.balance_metrics`;③ `n_comm_messages`
           恒为 0 —— 无机间通信,**真的是 0 不是"不适用"**(与二段式对 0 的口径注释
           同义)。⑤ 計画品質族(本场景无 VRP、无 waypoint 序列下发)照 lawnmower
           的既有惯例**不产出**,`report.py` 遇 `None`/缺键记 "—"。
        """
        d = self.per_vehicle_distance_m
        vt = self.visit_time_s[self.visited_mask]
        n_vis = int(self.visited_mask.sum())

        # --- ② 稼働率:MODE_OBSERVE 要拆成"移动去下一目标"与"拍照计时中" -----
        # `vehicle_mode` 只记了模式号,同一个 MODE_OBSERVE 帧到底是在贪心链上
        # 赶路还是在原地数拍照倒计时,**从记录数组本身分不出来**。但 dwell 消耗
        # 的帧数是 `cfg.dwell_time_s` / `cfg.dt_s` 与已完成観測数(`visited_mask`)
        # 的**解析函数** —— 每次観測严格消耗 `ceil(dwell_time_s/dt)` 帧
        # (`dwell_time_s<=0` 时 0 帧,R16 已钉死这条口径,见 `_complete_observation`
        # 调用点),不是估计,是由承诺的仿真步进规则算出的确定量,故可以从整段
        # MODE_OBSERVE 时长里把它减出来,得到"移动"份额。
        dt = float(self.meta.get("dt_s", self.cfg.dt_s))
        dwell_frames_per_event = (
            math.ceil(self.cfg.dwell_time_s / dt - 1e-9)
            if self.cfg.dwell_time_s > 1e-12 else 0)
        n_active = int(self.active_mask.sum())
        denom = n_active * int(self.cfg.n_vehicles)
        duty_dwell = ((n_vis * dwell_frames_per_event) / denom) if denom else 0.0
        observe_frac = self.duty_frac(MODE_OBSERVE)
        transit_from_observe = max(0.0, observe_frac - duty_dwell)
        duty_transit = (self.duty_frac(MODE_SURVEY) + self.duty_frac(MODE_RETURN)
                        + transit_from_observe)
        duty_switch = self.duty_frac(MODE_DESCEND) + self.duty_frac(MODE_ASCEND)
        # 不变量:5 个 MODE_* 穷举了全部状态,四项之和理论上恒为 1.0(浮点误差内)。
        # ⚠ 不许把 duty_switch 并进 idle(它不是闲着)或 dwell(它不是在拍)。
        duty_idle = max(0.0, 1.0 - duty_transit - duty_dwell - duty_switch)
        assert abs(duty_transit + duty_dwell + duty_switch + duty_idle - 1.0) < 1e-6, \
            "稼働率四项之和偏离 1.0 —— MODE_* 枚举与 duty_frac 口径不一致"

        fleet = float(d.sum())     # 没有独立 Leader,全部距离都已计入各车

        out: Dict[str, Any] = {
            "scenario": SCENARIO_ADAPTIVE,
            "t_complete_s": self.t_complete_s,
            "t_finish_s": self.t_finish_s,
            "duration_s": float(self.t_s[-1]) if self.t_s.size else 0.0,
            "t_last_observation_s": (float(np.nanmax(self.visit_time_s))
                                     if self.visited_mask.any() else float("nan")),
            "coverage": self.coverage,
            "visited": n_vis,
            "n_targets": self.n_targets,
            "missed_wp_ids": self.missed_wp_ids,
            "n_vehicles": int(self.cfg.n_vehicles),
            # --- 第 4 类专属诊断(不进跨方法表,供本方法自己的报告用) ---------
            "n_excursions": int(self.n_excursions),
            "switch_time_total_s": float(self.switch_time_total_s),
            "mode_switch_time_s": float(self.cfg.mode_switch_time_s),
            # --- ① 時間効率(跨方法) --------------------------------------
            "t_observation_mean_s": float(vt.mean()) if vt.size else float("nan"),
            "t_observation_median_s": float(np.median(vt)) if vt.size else float("nan"),
            "t_observation_p90_s": (float(np.percentile(vt, 90)) if vt.size
                                    else float("nan")),
            "t_per_target_s": (self.t_finish_s / n_vis if n_vis else float("nan")),
            # --- ② 稼働率 -------------------------------------------------
            "duty_transit_frac": duty_transit,
            "duty_dwell_frac": duty_dwell,
            "duty_switch_frac": duty_switch,
            "duty_idle_frac": duty_idle,
            "duty_productive_frac": 1.0 - duty_idle,
            "leader_hold_frac": 0.0,      # 没有队友要等
            "max_busy_time_s": (float(self.busy_time_s.max())
                                if self.busy_time_s.size else 0.0),
            # --- ③ 移動効率 -----------------------------------------------
            "per_follower_distance_m": [float(x) for x in d],
            "per_vehicle_visits": [int(x) for x in self.per_vehicle_visits],
            "max_distance_m": float(d.max()) if d.size else 0.0,
            "total_distance_m": fleet,
            "leader_distance_m": 0.0,     # 没有独立 Leader
            "fleet_distance_m": fleet,
            "shadow_error_max_m": 0.0,    # 没有影子模型
            "timed_out": bool(self.meta.get("timed_out", False)),
            # --- ④ 通信コスト:**真的是 0,不是"不适用"** --------------------
            # 无机间通信、无任务交换(契约行为规范第 10 条)。
            "n_comm_messages": 0,
            "channel_duty_frac": 0.0,
            "messages_per_target": 0.0,
            # --- ⑤ 計画品質:本场景无 VRP、无 waypoint 序列下发,概念上不存在,
            #   照 lawnmower 的既有惯例不产出这些键(report.py 遇缺键记 "—")。
        }
        out["distance_per_target_m"] = (fleet / n_vis if n_vis else float("nan"))
        # --- ⑥ 負荷均衡(R26:撤销 D27/R1 的结构性排除) -----------------------
        #   N>=2 时机间均衡是有内容的实测量,且**方向对第 4 类不利**(North 三等分
        #   != 负载三等分,实测距離不均衡 52%~72%),遮住它等于隐去对照组的短板。
        #   走**同一个** `metrics_util.balance_metrics`,口径与另外三个场景逐字相同,
        #   不新造公式;`busy_time_s` 的场景专属口径见该 property 的 docstring。
        #
        #   ⚠ N=1 **不产出这四个键**:单机没有"机间均衡"可言,而公式会给出
        #   0.0 / 1.0,在表里读起来像"完美均衡"。缺键由 `report.py` 记 "—"。
        #   这条不能靠 `applies_to` 挡 —— 它按场景生效,而机数是场景内的参数。
        if int(self.cfg.n_vehicles) >= 2:
            from .metrics_util import balance_metrics   # 局部 import,避免环依赖
            out.update(balance_metrics(d, self.busy_time_s))
        return out


# ======================================================================
# 主循环
# ======================================================================
def run_adaptive(cfg: Optional[AdaptiveConfig] = None,
                 world: Optional[MothraWorld] = None,
                 *, verbose: bool = False) -> AdaptiveResult:
    """跑一次同质自適応 AUV 基线(D26)。逐条对应 `contracts/adaptive.py` 行为规范 1-10。"""
    cfg = cfg or AdaptiveConfig()
    mw = world or build_mothra_world(cfg.sim)
    ds = mw.dataset
    n_t = ds.n
    dt = cfg.dt_s
    n_v = cfg.n_vehicles

    # 车道间距 = 声呐幅宽,与另外三个场景同一惯例(base.window_width_m)。
    window_cfg = mothra_window_config(look_back_m=cfg.window_look_back_m,
                                      width_m=cfg.window_width_m)
    segs = north_segments(mw.world.x_max_m, n_v)

    visit_time = np.full(n_t, np.nan, dtype=FLOAT)
    visit_by = np.full(n_t, -1, dtype=np.int32)
    visited = [False] * n_t

    vehicles: List[_Vehicle] = []
    for i, seg in enumerate(segs):
        path = _segment_track(mw.world, seg, cfg.window_width_m)
        leader = Leader(cfg.base, path=path)
        veh = _Vehicle(leader=leader, seg=seg, is_last=(i == n_v - 1))
        veh.pos = leader.position.copy()
        vehicles.append(veh)

    def _observable(veh: _Vehicle, i: int) -> List[int]:
        """归属自己(`_owns`)∩ 在自己窗口内 ∩ 未観測 的目标下标列表。

        "在自己窗口内" 用 `window_contains_world` 判 —— 它的判据正是
        `along_back_m(...) <= look_back_m 且 |横向偏移| <= width_m/2`
        (`msim.geometry.window` 已验收实现,`vrpsim.planner.available_pool`
        对另外两个场景的"窗口内"判定用的是同一个函数,这里沿用同一惯例)。
        """
        region = veh.leader.window(window_cfg)
        out: List[int] = []
        for j in range(n_t):
            if visited[j]:
                continue
            if not _owns(veh.seg, float(ds.targets_ned[j, 0]), veh.is_last):
                continue
            if window_contains_world(region, ds.targets_ned[j]):
                out.append(j)
        return out

    rec_t: List[float] = []
    rec_ln: List[List[float]] = []
    rec_pos: List[np.ndarray] = []
    rec_mode: List[List[int]] = []
    rec_dist: List[List[float]] = []
    rec_vis: List[int] = []

    max_return_err = 0.0
    timed_out = False
    t = 0.0
    while True:
        # --- 记录本拍状态 ---------------------------------------------------
        rec_t.append(t)
        rec_ln.append([float(v.leader.north) for v in vehicles])
        rec_pos.append(np.stack([v.pos.copy() for v in vehicles]))
        rec_mode.append([int(v.mode) for v in vehicles])
        rec_dist.append([float(v.distance_m) for v in vehicles])
        rec_vis.append(int(sum(visited)))

        # --- 终止判据:全部车辆归位测线、走完、且无未観測的归属目标 -----------
        if all(v.mode == MODE_SURVEY and v.leader.finished and not _observable(v, i)
               for i, v in enumerate(vehicles)):
            break
        if t > cfg.max_mission_time_s + 1e-9:
            timed_out = True
            if verbose:
                print(f"[adaptive] t={t:.1f}s 超过 max_mission_time_s,强制收尾")
            break

        # --- 推进一拍:对每台车按 mode 分派 -----------------------------------
        for i, veh in enumerate(vehicles):
            if veh.mode == MODE_SURVEY:
                if not veh.leader.finished:
                    # R13:航程取 Leader 自己的累计值之差,不用 speed*dt
                    # (Leader.step 内部按折线段裁剪,最后一拍走的可能不足 speed*dt)。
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
                # 规范 6:贪心链 —— 反复去当前位置最近的未観測目标
                if veh.dwell_s > 0.0:
                    veh.dwell_s -= dt
                    if veh.dwell_s <= 0.0:
                        _complete_observation(veh, i, t, visit_time, visit_by, visited)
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
                    # R16:dwell_time_s<=0 时没有计时可消耗,上面的 dwell 分支
                    # (`if veh.dwell_s > 0.0`)恒假、永远进不去 —— 当拍直接
                    # 完成観測,不能指望下一拍的递减来触发。
                    if veh.dwell_s <= 0.0:
                        _complete_observation(veh, i, t, visit_time, visit_by, visited)

            elif veh.mode == MODE_RETURN:
                # 规范 8:回到当初的离开点才恢复测线
                veh.pos, moved, arrived = _step_towards(
                    veh.pos, veh.departure, cfg.vehicle_speed_mps, dt)
                veh.distance_m += moved
                if arrived:
                    max_return_err = max(max_return_err, float(np.hypot(
                        *(veh.pos - veh.departure))))
                    veh.mode = MODE_SURVEY

        t = round(t + dt, 9)

    meta: Dict[str, Any] = {
        "max_return_error_m": float(max_return_err),
        "n_excursions_per_vehicle": [int(v.n_excursions) for v in vehicles],
        "switch_time_per_vehicle_s": [float(v.switch_time_s) for v in vehicles],
        "mode_switch_time_s": float(cfg.mode_switch_time_s),
        "n_vehicles": int(n_v),
        "timed_out": bool(timed_out),
        "dt_s": float(dt),
    }

    return AdaptiveResult(
        cfg=cfg,
        t_s=np.asarray(rec_t, dtype=FLOAT),
        leader_north_m=np.asarray(rec_ln, dtype=FLOAT),
        vehicle_pos=np.asarray(rec_pos, dtype=FLOAT),
        vehicle_mode=np.asarray(rec_mode, dtype=np.int32),
        vehicle_distance_m=np.asarray(rec_dist, dtype=FLOAT),
        visited_count=np.asarray(rec_vis, dtype=np.int32),
        visit_time_s=visit_time, visit_by=visit_by,
        waypoint_ids=np.asarray(ds.waypoint_id, dtype=np.int32),
        n_excursions=int(sum(v.n_excursions for v in vehicles)),
        switch_time_total_s=float(sum(v.switch_time_s for v in vehicles)),
        meta=meta,
    )


# ======================================================================
# 落盘 / 回读(结构照抄 `vrpsim/twophase.py`)
# ======================================================================
def save_adaptive_result(res: AdaptiveResult, npz_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    np.savez(npz_path,
             t_s=res.t_s, leader_north_m=res.leader_north_m,
             vehicle_pos=res.vehicle_pos, vehicle_mode=res.vehicle_mode,
             vehicle_distance_m=res.vehicle_distance_m,
             visited_count=res.visited_count, visit_time_s=res.visit_time_s,
             visit_by=res.visit_by, waypoint_ids=res.waypoint_ids,
             n_excursions=np.array(res.n_excursions, dtype=np.int32),
             switch_time_total_s=np.array(res.switch_time_total_s, dtype=FLOAT),
             meta_json=np.array(json.dumps(res.meta, ensure_ascii=False)))


def load_adaptive_result(npz_path: str) -> Dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as d:
        out = {k: d[k] for k in d.files if k != "meta_json"}
        out["meta"] = json.loads(str(d["meta_json"]))
    return out
