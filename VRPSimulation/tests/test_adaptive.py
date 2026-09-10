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
    base = MissionConfig(leader_speed_mps=0.7, follower_speed_mps=0.7, dwell_time_s=42.0)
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


def test_rejects_mismatched_leader_and_follower_speed():
    """同一台同质 AUV 不能有两个速度(R13)。

    Leader.step() 写死用 leader_speed_mps 推进测线,绕路阶段用
    vehicle_speed_mps(=follower_speed_mps)。两者不等会让同一台车
    沿测线一个速度、绕路另一个速度 —— 不报错、只静默偏掉结果,
    所以必须在构造时就拒绝。
    """
    with pytest.raises(ValueError, match="只有一个速度"):
        AdaptiveConfig(base=MissionConfig(leader_speed_mps=0.5,
                                          follower_speed_mps=0.7))
    # 相等则放行(默认 0.5/0.5)
    AdaptiveConfig(base=MissionConfig(leader_speed_mps=0.6,
                                      follower_speed_mps=0.6))
