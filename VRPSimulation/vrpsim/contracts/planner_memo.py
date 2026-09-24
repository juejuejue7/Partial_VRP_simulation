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
