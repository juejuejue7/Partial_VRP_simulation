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
