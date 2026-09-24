# 設計仕様 — 実験3:同一協作架構下の路径规划器消融(架构贡献 vs 规划器贡献)

- 日期:2026-09-25
- 角色:A0(team lead / 架构守门人)
- 状态:**草案,待人工批准后方可冻结为 D28**
- 基准文档:`project_summary.md`、`agent_team_harness.md`、`architecture_blueprint.md`、
  `VRPSimulation/vrpsim/contracts/DECISIONS.md`(D1–D27)、
  `docs/superpowers/specs/2026-09-10-four-architecture-comparison-design.md`(实验2,§2.2 即本实验基线)

---

## 0. 一句话

实验2 表明提案 ①(局部VRP,1L+2F 并行)在 18 个合成实例上优于 ②③④ⁿ³。
本实验回答:**这份优势有多少来自协作式架构本身,有多少来自为该架构配的局部VRP 规划器。**
做法是固定架构、只替换"池 + 起点 → 每台序列"这一步的规划器,
并对 ② 二段式做同样替换,构成 {并行, 逐次} × {exact, greedy, nearest, random} 析因。

附带回答:**哪种架构对规划器更鲁棒**(换朴素规划器后性能掉得更少)。

---

## 1. 规划器集合(人工已确认)

| 名称 | 分配 | 每台内部顺序 | 确定性 | ① 中 | ② 中 |
|---|---|---|---|---|---|
| `exact`(强基线,现状,D21+D24) | Held-Karp(2 台且池 ≤13)/ 否则 OR-Tools GLS | 由解给出 | ① 是;② 否(见 §6.2) | 每轮重规划 | 一次(44 点必走 OR-Tools) |
| `greedy`(现有 `_solve_greedy`) | min-max 感知最近邻 | 由构造顺序给出 | 是 | 每轮重规划 | 一次 |
| `nearest`(新) | 目标分给**离它最近的 Follower**(不看负载) | **FIFO** | 是 | **粘滞**,见 §2 | 一次 |
| `random`(新) | 目标**均匀随机**分给一台 | **FIFO** | 否 ⇒ 每实例 **5 个种子**(0–4) | **粘滞**,见 §2 | 一次 |

- nearest / random 分配后**不做**单台最优排序(人工裁决 (a):直接 FIFO)。
- 暂不增删规划器(人工裁决 (c))。

---

## 2. 朴素规划器语义:粘滞分配(人工裁决)

> 人工原话要旨:**实时调整是局部VRP 的特征**;朴素规划器在目标**首次进入池的那一刻**决定归属,之后不改。

背景:D15 规定每轮已下发未走到的队列尾**全部释放回池**、两台整体重规划。
若朴素规划器也无记忆地每轮重决策,random 会每 15 s 重新掷骰(抖动惩罚,虚增规划器贡献),
nearest 会变成"滚动最近"(已不朴素)。故:

1. **架构机制原样保留**:规划周期、声学握手、池定义(窗口内 ∩ 未访问 ∩ 未占用)、
   释放回池、`max_sequence_len` 截断、投影点(D21 追補)、Leader 等待策略(D16)——**一律不动**。
2. **归属粘滞**:目标第一次出现在某轮池中时决定 `owner`,写入后永不改变。
   释放回池后再被分发时,朴素规划器给出**同一** owner。
   - `nearest`:`owner = argmin_i ‖target − follower_positions[i]‖`,
     `follower_positions` 即 `plan_round` 收到的、由承诺队列解析推算到 `t_plan_s` 的确定量(D11,
     非"估计");距离相等取 id 小者。
   - `random`:`owner = H(planner_seed, waypoint_id) mod 2`,H 为固定的确定性整数哈希
     (**不得**用 Python 内建 `hash`——受 `PYTHONHASHSEED` 影响)。无状态、天然粘滞。
3. **FIFO 顺序**:每台序列 = 本轮池中 `owner` 为该台的目标,按 `first_seen_t_s` 升序,平局按 `waypoint_id` 升序。
4. **`first_seen_t_s` 定义(两架构同一物理事件)**:目标**首次落入 Leader 窗口**的仿真时刻,
   由循环**逐拍**(每个 `dt_s`)记录。
   - ①:`run_mission` 每拍判定,与规划器无关(exact/greedy 下同样记录,纯诊断,不影响其行为)。
   - ②:阶段1 期间同样逐拍记录。
   - 采用逐拍而非"首次入池的规划轮":后者粒度为 15 s,同轮进入的多个目标只能按 id 打平,
     与 ② 的逐拍粒度不一致。
   > 勘误(2026-09-25,最终审查):此前声称"或等价地由 `windows.first_seen_window` 的快照序号 × `dt_s`
   > 得出"——该等价不成立,已删除:`enumerate_windows` 按 `advance_threshold` 锚点取快照且只走单车道,
   > 不等于逐拍。见 §8.2-8。

### 2.1 ② 中 nearest 的已知退化(必须写入论文)

② 阶段2 一次性分配时,两台 Follower 均在起点 `(0,0)` / `(0,100)` 待机(阶段1 全程),
"最近"退化为**按 East = 50 m 一刀切**,每台再按发现顺序访问。
这是二段式结构(Follower 阶段1 待机)的直接推论,不是实验设计的刻意安排,
但它让 nearest 在两架构间的语义不对称 ⇒ §5.5 规定鲁棒性结论**不得仅凭 nearest**。

---

## 3. 契约与实现方案(方案 A,人工已选)

### 3.1 契约改动(A0)

```
contracts/mission.py :: MissionConfig
  solver: str = "exact"     # "exact" | "ortools" | "greedy" | "nearest" | "random"
  planner_seed: int = 0     # 仅 random 读取;其余规划器忽略

contracts/planner_memo.py (新)
  PlannerMemo:
    first_seen_t_s: float[n]   # NaN = 尚未被窗口揭示
    owner: int[n]              # -1 = 未归属;仅 nearest / random 写入
```

- `solver` 字段名沿用(不改名,避免波及 D21/D24 与既有脚本);契约注释须写明
  nearest / random 是"朴素分配规则"而非求解器,只为消融而设。
- 分发只许按 `solver` 这一**配置值**,不许按"哪个方法/哪个架构"的身份分支(同 D21/D24 精神)。
- `TwoPhaseConfig` 通过 `base` 代理 `solver` / `planner_seed`,**不另立字段**(D19 守护写法)。

### 3.2 数据流

**① 每一轮 `plan_round`**(只有"求解"一步分叉):
1. `available_pool` 不变。
2. `solver ∈ {exact, ortools, greedy}` → `solve_minmax_vrp_from`,**代码路径一行不改**。
3. `solver ∈ {nearest, random}` → `naive_planner.plan_*`:给池中 `owner == -1` 者定归属,
   再按 §2.3 产出每台序列(targets 下标序列,与 `solve_minmax_vrp_from` 的返回形状一致)。
4. 截断、投影、Assignment 组装不变;`Assignment.solver` 如实记 `nearest` / `random`。

**② `run_twophase`**:阶段2 那一次分配处按同一规则分发;
exact / greedy 走原 `solve_minmax_vrp_from` 调用(参数逐字不变)。

### 3.3 `plan_round` 签名

新增关键字参数 `memo: Optional[PlannerMemo] = None`。
`solver ∈ {nearest, random}` 且 `memo is None` ⇒ 抛 `ValueError`(不静默退化)。

---

## 4. 运行矩阵

| 架构 | exact | greedy | nearest | random |
|---|---|---|---|---|
| ① 局部VRP | 18 | 18 | 18 | 18 × 5 种子 |
| ② 二段式 | 18 | 18 | 18 | 18 × 5 种子 |

合计 **288 次**。18 实例 = 实验2 的 S0 / S5a / S5b(各 1)+ S1 / S2 / S3(各 seed 0–4)。

- 其余配置**全部沿用实验2 `scripts/17_compare_arms.py`**(含 `--max-time` 口径),不新设任何数字。
- ③ lawnmower、④ⁿ³ 同質自適応**不重跑**,直接读 `data/arms/<实例>/` 落盘结果
  (二者确定性,R26 已验证逐位复现)。④ⁿ¹ 硬件数与 ① 不同,不作分解基线
  (与五臂 methods_compare 图去掉 adaptive_n1 的决定一致)。
- ② exact **在本批次重跑**(同批次自洽);与实验2 报告的差异(已知 S1 约 2%,见
  `logs/arms_summary.md` ⑦)在实验3 报告中以脚注如实说明。

---

## 5. 指标、分解与鲁棒性口径

### 5.1 指标(全部取自 `contracts/metrics.py` 现有 `MetricSpec`,不新造口径)

- **核心**:`t_per_target_s`
- **辅助**:`t_complete_s`、`fleet_distance_m`、`max_distance_m`、**`load_imbalance_time_frac`**(時間不均衡,D19)
- **健康表**(先于一切):每格覆盖率、是否超时未终止。覆盖率 < 100% 的格在分解表标 ⚠ 且**不参与分解**
  (截断后的数不能算占比)。

### 5.2 相对 ③ / ④ⁿ³ 的分解(每个朴素 p ∈ {greedy, nearest, random} 各一组)

越小越好的指标(本节五个指标全部如此):
```
总提升      T   = m(X) − m(①,exact)
架构贡献    A_p = m(X) − m(①,p)
规划器贡献  P_p = m(①,p) − m(①,exact)          A_p + P_p ≡ T
规划器占比       = P_p / T
```
- random 的 m 取 5 种子均值。
- **场景级占比 = 均值之比**(先对实例取均值再相除),不用比值之均值。
- **"—" 阈值**:时间/距离类 |T| < m(①,exact) 的 **5%**;比例类(`load_imbalance_time_frac`)
  |T| < **1 个百分点**。标 "—" 时只报绝对差。
- **A_p < 0 照实报告,不截断**(规划器占比 > 100%,含义:换朴素规划器后 ① 已不如 X)。
- 结论以**区间**呈现:规划器占比 ∈ [p=greedy 时, p=random 时](nearest 同列并报)。
- `load_imbalance_time_frac` 对 ④ⁿ³ 不适用(D27 排除 adaptive)⇒ 该格 "—"。

### 5.3 相对 ② 的 2×2 析因(每个 p 各一组)
```
架构主效应   = ½[(m②,exact − m①,exact) + (m②,p − m①,p)]
规划器主效应 = ½[(m①,p − m①,exact) + (m②,p − m②,exact)]
交互项      =    (m②,p − m②,exact) − (m①,p − m①,exact)
```
交互项 > 0 ⇔ 换朴素规划器后 ② 掉得比 ① 多。

### 5.4 鲁棒性

- 退化比 `D(arch, p) = m(arch, p) / m(arch, exact)`,越接近 1 越鲁棒。
- 判据:18 实例上 `D(①,p) < D(②,p)` 的成对**符号检验**(报胜/负/平与双侧 p 值);
  样本仅 18,不做 t 检验。平局(|差| < 1e-9)计入平,不参与检验。
- 比例类指标 `load_imbalance_time_frac` 分母可能近 0 ⇒ 鲁棒性**只对时间/距离类指标**计算退化比,
  该指标只报 §5.3 的绝对差析因。

### 5.5 结论的成立条件(写入论文)

1. "① 对规划器更鲁棒"仅当 **greedy 与 random 两者方向一致**时成立;nearest 因 §2.1 退化不单独作证。
2. ② exact 自带约 2% 的 OR-Tools 挂钟噪声(§6.2),`D(②,p)` 分母随之浮动;
   量级远小于预期朴素退化,但须显式声明。

---

## 6. 不变性

### 6.1 硬性(人工裁决)

**① exact 在全部 18 实例上重跑,结果与实验2 落盘 `data/arms/<实例>/mission.npz`
(及 `mission_assignments.json` / `mission_timeline.csv`)逐位相同。**
依据:① 18 实例全部轮次走 Held-Karp(`logs/arms_summary.md` ⑤),与挂钟无关,必须可逐位复现。
exact 与 greedy 的代码路径不改一行;`first_seen_t_s` 记录是纯旁路。

### 6.2 不作要求(人工裁决)

② exact 在 44 点实例上走挂钟预算的 OR-Tools GLS,本身不逐位可复现(R26 ⑦),**不设不变性验收**。
不改 OR-Tools 终止条件(R26 留下的待决项仍待决)。

---

## 7. 文件与归属(硬纪律 §5:每文件唯一角色)

| 文件 | 动作 | 归属 |
|---|---|---|
| `vrpsim/contracts/mission.py` | 改:`solver` 取值 + `planner_seed` | A0 |
| `vrpsim/contracts/planner_memo.py` | 新建:`PlannerMemo` | A0 |
| `vrpsim/contracts/DECISIONS.md` | 改:新增 **D28** | A0 |
| `vrpsim/naive_planner.py` | 新建:`plan_nearest` / `plan_random` / 确定性哈希 | 实现 |
| `vrpsim/planner.py` | 改:`plan_round(memo=None)` 分发 | 实现 |
| `vrpsim/mission.py` | 改:持有 `PlannerMemo`、逐拍记 `first_seen_t_s` | 实现 |
| `vrpsim/twophase.py` | 改:阶段1 记 `first_seen_t_s`、阶段2 分发 | 实现 |
| `scripts/21_run_planner_ablation.py` | 新建:批跑 288 次 → `data/ablation/<实例>/` | 实现(评估) |
| `scripts/22_summarise_planner_ablation.py` | 新建:健康表 / 分解表 / 析因表 / 符号检验 → `logs/planner_ablation_summary.md` | 实现(评估) |
| `tests/test_naive_planner.py`、`tests/test_planner_ablation.py` | 新建 | A1 测试 |

`contracts/metrics.py` **不改**(全部指标已存在)。

---

## 8. 验收标准(不信自报:每条须有真实通过的测试)

### 8.1 不变性(硬性)
1. ① exact 18 实例重跑与 `data/arms/` 落盘**逐位相同**(§6.1)。
2. 现有 **400 passed / 1 skipped** 不回归。
3. `memo=None` 且 `solver ∈ {exact, greedy}` 时,`plan_round` 与改动前逐位相同。

### 8.2 朴素规划器语义
4. **粘滞**:`owner` 一经写入,后续每轮(含释放回池后再分发)不变。
5. **nearest**:归属 = 首次入池那轮离它最近的 Follower;等距取 id 小者。
6. **random**:归属仅由 `(planner_seed, waypoint_id)` 决定,与轮次、池内容无关;
   跨进程逐位复现(不依赖 `PYTHONHASHSEED`);5 个种子下的归属不全相同。
7. **FIFO**:每台序列按 `first_seen_t_s` 升序、平局按 `waypoint_id` 升序;截断与投影逻辑不变。
8. **口径一致**:`first_seen_t_s` = 目标首次落入 Leader 窗口的仿真时刻;
   ② 中与 ① 同定义:在 ① Leader 首次停船之前被揭示的目标,两架构 first_seen_t_s 逐位相等。
9. **② nearest**:起点 `(0,0)/(0,100)` 下等价于按 East = 50 m 切分(钉住 §2.1,防误读为 bug)。
10. `Assignment.solver` 如实记录 `nearest` / `random`;`solver ∈ {nearest, random}` 且 `memo is None` 抛 `ValueError`。

### 8.3 分析口径
11. 分解恒等式 `A_p + P_p = T` 逐实例成立;析因三项与手算样例一致。
12. "—" 阈值(相对 5% / 绝对 1 pp)与 "A_p < 0 不截断" 各有测试。
13. 符号检验对构造样例给出已知的胜/负/平与 p 值。

---

## 9. 明确不做

- 不做 RL。
- 不改 OR-Tools 终止条件;不对 ② exact 设不变性。
- 不改 ③ ④ 代码,不重跑 ③ ④。
- 不做"分配 × 排序"二次拆分(nearest / random 固定 FIFO)。
- 不做"粘滞 vs 无记忆"因子(人工裁决:朴素规划器一律粘滞)。
- 不改 `contracts/metrics.py`。

---

## 10. 待人工批准后冻结

- **D28 — 实验3 规划器消融口径**:§1、§2(含 §2.1 已知退化)、§3.1 契约、§5 全部、§6 不变性口径。

按 CLAUDE.md「不静默定稿」,以上经人工批准后方可写入 `DECISIONS.md`。
