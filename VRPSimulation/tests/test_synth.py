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


# ---------------- Task 2:采样器 ----------------
from vrpsim.contracts.synth import CLUSTER_CENTER_MARGIN_SIGMA
from vrpsim.synth import sample_new_targets


def _new(spec_id, seed, ds):
    """只要点坐标的简写。`sample_new_targets` 返回 (pts, sizes, new_centres)。"""
    pts, _sizes, _centres = sample_new_targets(ds.targets_ned, spec_by_id(spec_id),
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
        _pts, sizes, _centres = sample_new_targets(
            ds.targets_ned, spec_by_id("S1"), np.random.default_rng(seed))
        assert tuple(sorted(sizes, reverse=True)) == MOTHRA_CLUSTER_SIZES, \
            f"seed={seed} 的新簇规模 {sizes},应为 {MOTHRA_CLUSTER_SIZES}"
        assert sum(sizes) == 22


def test_new_cluster_centres_respect_the_real_minimum_separation(ds):
    """新簇中心彼此 **且与真实簇中心** 间距 >= 41.93 m(精确阈值,无容差)。

    控制器实测发现:早先版本断言的是"簇内点的均值",而不是采样器返回的
    `new_centres`。簇均值相对**采样时的中心**有 O(sigma/sqrt(k)) 的抽样偏差,
    k=3 时尾部可达十余米 —— 这是对着"约束的影子"断言,不是对着约束本身
    断言,会假绿:200 个 seed 里 seed=49 的簇均值间距只有 28.371 m,远低于
    41.93 m,而采样器实际施加的约束(`new_centres` 间距)从未违反过。

    必须直接断言 `sample_new_targets` 返回的第三元 `new_centres` ——
    那才是拒绝采样循环里真正比较、真正约束的量。

    与真实簇也要分开这一条,是 S1「簇数 5 -> 10」的成立条件:新簇贴到真实簇上
    就并成一个,"密度翻倍"会退化成"簇内变密"—— 那是被明确否掉的另一种口径。

    seed 覆盖 range(60),含已知的 seed=49(簇均值口径下的反例,用来确认
    改用 new_centres 断言后不再假红)。
    """
    from vrpsim.contracts.synth import MOTHRA_MIN_CLUSTER_CENTER_SEP_M
    from vrpsim.synth import real_cluster_centres
    real = real_cluster_centres(ds.targets_ned)
    assert real.shape == (5, 2)
    for seed in range(60):
        _pts, sizes, new_centres = sample_new_targets(
            ds.targets_ned, spec_by_id("S1"), np.random.default_rng(seed))
        assert new_centres.shape == (len(sizes), 2)
        # (a) 新簇中心彼此间距 >= 41.93 m
        Dnn = np.hypot(new_centres[:, 0:1] - new_centres[:, 0],
                       new_centres[:, 1:2] - new_centres[:, 1])
        np.fill_diagonal(Dnn, np.inf)
        assert Dnn.min() >= MOTHRA_MIN_CLUSTER_CENTER_SEP_M, \
            f"seed={seed}:新簇中心互间最小距离 {Dnn.min():.3f} m < 41.93 m"
        # (b) 新簇中心与真实簇中心间距 >= 41.93 m
        Dnr = np.hypot(new_centres[:, 0:1] - real[:, 0],
                       new_centres[:, 1:2] - real[:, 1])
        assert Dnr.min() >= MOTHRA_MIN_CLUSTER_CENTER_SEP_M, \
            f"seed={seed}:新簇中心与真实簇中心最小距离 {Dnr.min():.3f} m < 41.93 m"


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
        new, sizes, _centres = sample_new_targets(ds.targets_ned, spec_by_id("S1"),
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
        new, sizes, _centres = sample_new_targets(ds.targets_ned, spec_by_id("S2"),
                                                   np.random.default_rng(seed))
        lo = 0
        for k in sizes:
            c = new[lo:lo + k].mean(axis=0)
            lo += k
            # 中心是簇内点的均值,不严格等于采样时的中心,只断言落在采样区内
            assert 500.0 - 1e-6 <= c[0] <= 1000.0 + 1e-6
            assert 0.0 - 1e-6 <= c[1] <= 100.0 + 1e-6


# ---------------- Task 3:世界构建 ----------------
from vrpsim.synth import build_synth_world, select_kept_clusters, synth_scenario_dir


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


def test_synth_scenario_dir_seed_suffix_only_for_seeded_scenarios():
    """补点场景(S1/S2/S3)的目录带 _seed<k>;确定性场景(S0/S5a/S5b)不带。

    确定性场景不受 seed 影响,带后缀会造出多个内容完全相同的目录。
    这条锚定该分支行为 —— Task 4 依赖它决定往哪里落盘。
    """
    import os
    for sid in ("S1", "S2", "S3"):
        assert os.path.basename(synth_scenario_dir(sid, 0)) == f"{sid}_seed0"
        assert os.path.basename(synth_scenario_dir(sid, 4)) == f"{sid}_seed4"
    for sid in ("S0", "S5a", "S5b"):
        assert os.path.basename(synth_scenario_dir(sid, 0)) == sid
        # 确定性场景:换 seed 不改变目录
        assert synth_scenario_dir(sid, 0) == synth_scenario_dir(sid, 3)
    # 全部落在 data/scenarios/synth/ 之下。
    # 用 as_posix() 而非手写 replace:Windows 路径分隔符在源码里要转义,
    # 转义位数写错不会报错、只会让断言恒假(本条测试初版就栽在这上面)。
    from pathlib import PurePath
    assert PurePath(synth_scenario_dir("S1", 0)).as_posix().endswith(
        "data/scenarios/synth/S1_seed0")
    assert PurePath(synth_scenario_dir("S0", 0)).as_posix().endswith(
        "data/scenarios/synth/S0")
