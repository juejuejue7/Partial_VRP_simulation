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
    assert spec_by_id("S5a").keep_clusters == ("C1", "C4")
    assert spec_by_id("S5b").keep_clusters == ("C2", "C5")
    assert spec_by_id("S0").keep_clusters is None
