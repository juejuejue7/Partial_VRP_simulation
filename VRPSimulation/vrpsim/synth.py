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
