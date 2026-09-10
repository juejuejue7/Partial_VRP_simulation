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

import os
from dataclasses import replace as _dc_replace
from typing import List, Tuple

import numpy as np

from msim.contracts.config import WorldConfig
from msim.geometry.grid import Grid

from .contracts.config import FieldBuildConfig, mothra_window_config
from .contracts.dataset import MothraDataset
from .contracts.frames import NEDFrame
from .contracts.mission import MissionConfig
from .contracts.synth import (CLUSTER_CENTER_MARGIN_SIGMA, MOTHRA_CLUSTERS,
                              MOTHRA_CLUSTER_SIZES, MOTHRA_INTRA_SIGMA_M,
                              MOTHRA_MIN_CLUSTER_CENTER_SEP_M,
                              MOTHRA_MIN_SEPARATION_M, SynthScenarioSpec,
                              spec_by_id)
from .field import build_probability_field
from .world import MothraWorld, build_mothra_world

__all__ = ["sample_new_targets", "MAX_REJECTION_TRIES", "MAX_CENTER_TRIES",
           "real_cluster_centres", "select_kept_clusters",
           "build_synth_world", "synth_scenario_dir", "SYNTH_WORLD_VERSION"]

SYNTH_WORLD_VERSION = "synth-1"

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
                       ) -> Tuple[np.ndarray, Tuple[int, ...], np.ndarray]:
    """采样 `spec.n_new_clusters` 个新簇。

    返回 `(pts, sizes, new_centres)`:
      pts         (22, 2) float64,新点坐标 [N, E],**按簇顺序连续存放**
      sizes       实际用的簇规模序列 = MOTHRA_CLUSTER_SIZES 的一个随机排列
      new_centres (n_new_clusters, 2) float64,**采样时实际使用的新簇中心**
                  (循环里的 `(cx, cy)`),按 `sizes` 的顺序、不含真实簇中心

    把 `sizes` 一并返回,是为了让调用方能**直接**按簇切片,而不必对结果重新
    聚类 —— 重聚类是个会因合法几何而失败的代理(两个中心即便隔了
    41.93 m,各自散开 2 sigma 后最近点对仍可能落进 eps=22 m 内)。

    把 `new_centres` 一并返回,是因为它才是采样器**真正施加约束**的量
    (>= 41.93 m 的间距检验就是对着它做的);簇内点的均值只是它的一个
    带噪估计,偏差量级 O(sigma/sqrt(k)),k=3 时尾部可达十余米 —— 拿簇内
    点均值去反推"新簇中心是否满足最小间距"会因这个抽样偏差而失真
    (对着影子断言,不是对着约束本身断言)。

    `spec.n_new_clusters == 0` 时返回 `(np.zeros((0,2)), (), np.zeros((0,2)))`。
    """
    if spec.n_new_clusters == 0:
        return np.zeros((0, 2), dtype=FLOAT), (), np.zeros((0, 2), dtype=FLOAT)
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
    # 只记录**本次新采样**的簇中心(不含上面预置的真实簇中心),按 sizes 的
    # 顺序对应 —— 这是采样器真正施加 >= 41.93 m 约束的对象,见函数 docstring。
    new_centres: List[np.ndarray] = []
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
        new_centres.append(np.array([cx, cy], dtype=FLOAT))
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
    return (np.asarray(out, dtype=FLOAT), tuple(sizes),
            np.asarray(new_centres, dtype=FLOAT))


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
    """把新点接到真实点后面。新点属性**按字段分三种策略**,不是统一的有放回抽样。

    ⚠ 真实点的所有字段**原样保留在前 N 行**,新点 waypoint_id 从 23 起。

    | 字段 | 策略 | 理由 |
    |---|---|---|
    | `height_m` / `type_` / `depth_D_m` | 从真实点经验分布**有放回抽样**(同一 rng) | 保住 14:8 的类型比与 4-18 m 的高度范围 |
    | `lon` / `lat` | 取**最近真实点**的值(确定性,非抽样) | 合成点没有真实经纬度;随机抽会把点放到地理上毫不相干的位置,最近邻至少保持局部一致。**对合成点无溯源意义**,meta 里已标注 |
    | `sequence_id` | 赋**全新连续整数**(与 waypoint_id 同值) | 契约里它的语义是「源表 Sequence ID,供回溯」;**有放回抽样会产生重复 ID,直接破坏该语义** |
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
