# OP-01：自连接联合状态与选优事件 Choice 算子

> **状态**：设计规范（待实验验证） | **对应提案**：[提案汇总 §一.1](../../discussions/2026-11-30-physical-operator-zoo.md#1-自连接联合状态与选优事件-choice-算子) | **通用规范**：[README.md](README.md)
> **适用逻辑算子**：二路/多路同表自连接（`R ⋈ R`、`A ⋈ B ⋈ C`） | **开发集 D**：`Q063`、`Q064` | **验证集**：V-record `Q063`/`Q064`；V-query `Q069`、`Q081` 及多路派生任务 `D/V-chain`、`D/V-star`、`D/V-triangle`

---

## 1. 任务契约与设计思路

- **输入**：
  - **二路联合状态模式**：非对角无序对 $\{a, b\}$（$a \neq b$），按确定性次序绑定至中性槽位 $(\text{Item 1}, \text{Item 2})$；互斥完备 4 态空间 $\mathcal{Y}_2 = \{00, 10, 01, 11\}$（均不成立、仅 $1\to 2$、仅 $2\to 1$、双向均成立）。
  - **多路选优展开模式**：固定锚点 $r$ 与 $k$ 条同表候选 $\{s_1, \dots, s_k\}$（或同表小团 $\{a, b, c\}$）；组内选优事件空间（含 `opt_none` 吸收项）。
- **输出**：
  - 4 态联合分布 $q(y),\, y \in \mathcal{Y}_2$ 及边缘分数 $\tilde{p}_{1\to 2} = q(10) + q(11)$、$\tilde{p}_{2\to 1} = q(01) + q(11)$；
  - 选优事件分布 $q_{\mathrm{sel}}(e)$（仅作展开优先级，不等同于独立边匹配概率）；
  - 审计元数据（原始分布、有效质量 $M_{\text{valid}}$、回退标记、资源向量）。
- **结构前提与边界**：
  - 不假设自连接对称、反对称或唯一匹配；无序容器 $\{a, b\}$ 仍严格绑定两条有序边 $(a, b)$ 与 $(b, a)$。
  - 对角对 $(a, a)$（若契约保留）直接走单边逐对判断，不进入 4 态容器。
  - **选优事件与完整状态分离**：两者使用独立问题/读出，不混入同一非互斥选项集。
- **核心思路与闭合路径**：
  1. **二路 4 态联合**：一次前向同时读取 `{Item 1, Item 2}` 并输出双向联合分布，消除 `[D]` 重复编码并保留正反方向比较语境。
  2. **多路选优 + 局部闭合**：避免多路自连接 $2^m$ 状态爆炸（如三元组 6 边对应 64 态），先由选优 `choice` 排序高潜力候选/方向，再对选中项调用 4 态 `choice` 或逐边 `noul` 补齐精确边并组装多路绑定。
  3. **单边局部复核**：当联合分布质量集中于单边分歧（如 $q(10)+q(11)$ 极高仅反向不确定），按校准风险仅复核分歧方向，避免整对双边重算。

---

## 2. 对比 Baseline 的优化来源

```mermaid
flowchart LR
    subgraph B["Baseline：逐对独立 noul（2 次请求 / 2 次编码 D）"]
        direction TB
        B1["Req 1: input=[P, B(a,b), D(a,b)] | question: noul P(a,b)"] --> O1["p_raw(a→b)"]
        B2["Req 2: input=[P, B(b,a), D(b,a)] | question: noul P(b,a)"] --> O2["p_raw(b→a)"]
    end

    subgraph S["Fair Control (Shared-2B)：共享输入双分支 noul（1 次请求 / 1 次编码 D）"]
        direction TB
        S0["Req 1: input=[P, B_sym(1,2), D(1,2)]"]
        S0 --> S1["q_fwd: noul P(1→2)"]
        S0 --> S2["q_rev: noul P(2→1)"]
    end

    subgraph OP["OP-01：4 态联合状态 Choice（1 次请求 / 1 次编码 D / 1 个联合头）"]
        direction TB
        OP0["Req 1: input=[P, B_sym(1,2), D(1,2)] | question: choice {s_00, s_10, s_01, s_11}"]
        OP0 --> OP1["q(00), q(10), q(01), q(11) -> 边缘化 + 校准 + 局部单边复核"]
    end
```

| 比较维度 | 逐对 Baseline（DM `noul` / LLM 逐对） | `Shared-2B`（Fair Control） | OP-01 联合状态 `Choice`（2-way 4 态） | OP-01 选优展开（多路 $k$ 候选） |
|---|---|---|---|---|
| **基本判断单位** | 单条有序边 $(a, b)$ | 无序对 $\{a, b\}$ 上两条独立边 | 无序对 $\{a, b\}$ 上 4 态联合事件 | 锚点与 $k$ 候选 / 小团组内选优 |
| **每对非对角边请求数** | 2 次 | DM：1 次（2 questions）；LLM：2 次（共享前缀） | **1 次（1 question / 1 forward）** | 1 次粗定位 + 按优先级展开 |
| **`[D]` 编码次数** | 2 次（左右颠倒无法跨方向复用缓存） | 1 次（DM 共享 `input`；LLM 命中前缀缓存） | **1 次（物理单次传输与编码）** | 1 次编码整组候选 |
| **决策头 / 解码步数** | 2 次二元头 / 2 步读出 | 2 次二元头 / 2 步读出 | **1 次 4 分类头 / 1 步读出** | 1 次 $(k+1)$ 分类头 + 局部精判 |
| **跨方向联合信息** | 无 | 弱/无（两个 `noul` 头隔离） | **有（显式 $q(00..11)$ 与单边分歧信号）** | 组内相对竞争优先级 |
| **优化归因** | 基准参照 | **纯共享输入 / 前缀缓存收益** | **缓存外再省 1 次头/调度 + 联合建模与单边复核** | **剪除多路无效展开分支** |

- **附加代价（异列字段扩张）**：同列自连接（$C_L = C_R$）无额外字段开销；异列自连接（$C_L \neq C_R$）须对 `Item 1`、`Item 2` 均渲染并集列 $C_{\cup} = C_L \cup C_R$，导致单次 `[D]` 长度膨胀，需计入 $c_{\mathrm{joint}}$。

---

## 3. 提示词结构与跨模型实现

**统一渲染与绑定规则**：
- **规范槽位**：默认按 `doc_id` 字典序分配 `Item 1 := min(a, b)`、`Item 2 := max(a, b)`；开发诊断增设**槽位交换组**（互换 `Item 1`/`Item 2`）检测位置偏置（$q_{a,b}(10)$ vs $q_{b,a}(01)$）。
- **字段投影**：Baseline 仅渲染当前方向的 $(C_L, C_R)$；`Shared-2B` 与 OP-01 均按固定列序渲染 $C_{\cup}$，并在 `[B]` 中注明两方向各自的合法读取列。

### 3.1 Decision Model（`gemini-decision-1` + `Tacit-9B`）

#### (1) `gemini-decision-1` Baseline：逐对独立 `noul`（非对角对需发 2 次，第二次交换 `Left`/`Right`）

```json
{
  "model": "gemini-decision-1",
  "input": "[P] P(a, b): a supplies materials that b can be used with.\n[B] a := Left (visible fields: description_json); b := Right (visible fields: description_json).\n[D]\nLeft.description_json: <Item a field content>\nRight.description_json: <Item b field content>",
  "questions": {
    "edge_ab": {
      "type": "noul",
      "instructions": "[R] Judge an ordered semantic join.\n[E] Use only the supplied fields. Require support for every constraint.\n[U] Missing evidence does not establish a positive assertion. For an explicit 'not mentioned' condition, inspect the complete allowed field view.",
      "criteria": {
        "true_description": "P(Left, Right) is established under [E] and [U].",
        "false_description": "P(Left, Right) is false or not established under [E] and [U]."
      }
    }
  }
}
```

#### (2) `gemini-decision-1` Fair Control：`Shared-2B`（单 `input` + 双独立 `noul`）

```json
{
  "model": "gemini-decision-1",
  "input": "[P] P(a, b): a supplies materials that b can be used with.\n[B] Two items (Item 1, Item 2) from the same table. Forward (1 -> 2): a := Item 1 (description_json), b := Item 2 (description_json). Reverse (2 -> 1): a := Item 2 (description_json), b := Item 1 (description_json).\n[D]\nItem 1.description_json: <Item 1 field content>\nItem 2.description_json: <Item 2 field content>",
  "questions": {
    "dir_1_to_2": {
      "type": "noul",
      "instructions": "[R] Judge the ordered semantic join for direction (a := Item 1, b := Item 2).\n[E] Use only the supplied allowed fields for each role. Require support for every constraint.\n[U] Missing evidence does not establish a positive assertion. For an explicit 'not mentioned' condition, inspect the complete allowed field view.",
      "criteria": {
        "true_description": "P(Item 1, Item 2) is established under [E] and [U].",
        "false_description": "P(Item 1, Item 2) is false or not established under [E] and [U]."
      }
    },
    "dir_2_to_1": {
      "type": "noul",
      "instructions": "[R] Judge the ordered semantic join for direction (a := Item 2, b := Item 1).\n[E] Use only the supplied allowed fields for each role. Require support for every constraint.\n[U] Missing evidence does not establish a positive assertion. For an explicit 'not mentioned' condition, inspect the complete allowed field view.",
      "criteria": {
        "true_description": "P(Item 2, Item 1) is established under [E] and [U].",
        "false_description": "P(Item 2, Item 1) is false or not established under [E] and [U]."
      }
    }
  }
}
```

#### (3) `gemini-decision-1` OP-01a：2-way 4 态联合状态 `choice`

```json
{
  "model": "gemini-decision-1",
  "input": "[P] P(a, b): a supplies materials that b can be used with.\n[B] Two items (Item 1, Item 2) from the same table. Forward (1 -> 2) binds a := Item 1 (description_json), b := Item 2 (description_json). Reverse (2 -> 1) binds a := Item 2 (description_json), b := Item 1 (description_json).\n[D]\nItem 1.description_json: <Item 1 field content>\nItem 2.description_json: <Item 2 field content>",
  "questions": {
    "joint_4state": {
      "type": "choice",
      "instructions": "[R] Evaluate the ordered semantic join P(a, b) in BOTH directions (Forward: 1 -> 2 and Reverse: 2 -> 1) and select the single mutually exclusive joint outcome.\n[E] Use only the supplied allowed fields for each role. Require explicit support for every constraint in each satisfied direction.\n[U] Missing evidence does not establish a positive assertion; treat unsupported directions as FALSE. For an explicit 'not mentioned' condition, inspect the complete allowed field view.",
      "criteria": {
        "s0_neither": "Neither direction is established under [E] and [U]: P(Item 1, Item 2) is FALSE and P(Item 2, Item 1) is FALSE.",
        "s1_forward_only": "ONLY Forward (1 -> 2) is established under [E] and [U]: P(Item 1, Item 2) is TRUE, while P(Item 2, Item 1) is FALSE.",
        "s2_reverse_only": "ONLY Reverse (2 -> 1) is established under [E] and [U]: P(Item 1, Item 2) is FALSE, while P(Item 2, Item 1) is TRUE.",
        "s3_both": "BOTH directions are established under [E] and [U]: P(Item 1, Item 2) is TRUE and P(Item 2, Item 1) is TRUE."
      }
    }
  }
}
```

- **DM 接口约定**（见[键名与顺序敏感度探测](../../experiments/2026-11-20-gemini-decision-choice-order-and-key-sensitivity.md)）：正文全部置入 `input`（`tagged` 风格），`criteria` 仅放短状态定义；键名按字典序固定（`s0_neither < s1_forward_only < s2_reverse_only < s3_both`），消融实验可替换为纯中性键 `opt_00..opt_03` 排查键名语义偏置。

#### (4) `gemini-decision-1` OP-01b：多路选优事件 `choice`（阶段 1 排序 + 阶段 2 局部验证）

```json
{
  "model": "gemini-decision-1",
  "input": "[P] P(a, b): a supplies materials that b can be used with.\n[B] Anchor r (description_json) and k candidates [C1]..[Ck] (description_json) from the same table, listed in arbitrary order. Candidate pairings are ordered as (a := Anchor r, b := Candidate Ci).\n[D]\nAnchor r.description_json: <Anchor r field content>\n[C1].description_json: <Candidate 1 field content>\n[C2].description_json: <Candidate 2 field content>\n...\n[Ck].description_json: <Candidate k field content>",
  "questions": {
    "select_top_candidate": {
      "type": "choice",
      "instructions": "[R] Given Anchor r and candidates [C1]..[Ck] in arbitrary order, identify which single candidate most strongly satisfies P(Anchor r, Candidate) under [E] and [U], or select None if no candidate has clear support. (This ranks candidates for verification, not an exhaustive match set.)\n[E] Use only the supplied fields. Require support for every constraint.\n[U] Missing evidence does not establish a positive assertion.",
      "criteria": {
        "opt_00": "None of [C1]..[Ck] has clear evidence satisfying P(Anchor r, Candidate) under [E] and [U].",
        "opt_01": "Candidate [C1] most strongly satisfies P(Anchor r, [C1]).",
        "opt_02": "Candidate [C2] most strongly satisfies P(Anchor r, [C2]).",
        "opt_0k": "Candidate [Ck] most strongly satisfies P(Anchor r, [Ck])."
      }
    }
  }
}
```

- **阶段 2 闭合**：按 $q_{\mathrm{sel}}$ 优先级对选中候选调用 4 态 `choice` 或逐边 `noul` 闭合；三元组小团 $\{a, b, c\}$ 变体可将 6 条有向边 + `None` 编码为 7 选项 `opt_00..opt_06`，仅决定优先核验顺序。

#### (5) 本地蒸馏 DM：`Tacit-9B`（`/srv/models/decision`）同构映射

| 抽象模块 | `Tacit-9B` 字段 | 说明 |
|---|---|---|
| `[P] + [B] + [D]` | `state` | 置于 `State:` 段；同对/同组命中 vLLM Prefix Cache |
| `[R] + [E] + [U]` | `question` | 置于 `Question:` 段 |
| `[O]` | `options` | Baseline（`kind="noul"`）省去 `options` 读 `Yes/No`；OP-01（`kind="choice"`）传入 4 条状态描述，单步归一化 `A..D` logits |
| `[G] + [A]` | 原生单步读出头 | 零生成 Token；`adaptive=True` 时对 top-2 logprob 间隔小于 $\tau_{\text{tacit}}$ 的低置信样本升级至 CoT 复核 |

### 3.2 通用自回归 LLM（`Qwen3.5-9B` / `Qwen3.8-27B`）

- **Baseline 与 `Shared-2B`**：Baseline 沿用 [prompt_structure.md §3.1](../prompt_structure.md#31-llm)；`Shared-2B` 共享 `SYSTEM + [P] + [B_sym(Item 1, Item 2)] + [D]` 前缀，仅末尾 `[O]` 分别询问正反两向，末尾拼 `[A] = <think>\n\n</think>\n\n<answer>` 单步 `max_tokens=1` 读取 `TRUE`/`FALSE` logprobs。
- **OP-01a（2-way 4 态联合 `Choice`）**：

```text
SYSTEM
  [R] Judge an ordered semantic join in BOTH directions between two records (Item 1 and Item 2) from the same table.
  [E] Use only the supplied allowed fields for each role. Require support for every constraint in each satisfied direction.
  [U] Missing evidence does not establish a positive assertion; treat unsupported directions as FALSE.
      For an explicit "not mentioned" condition, inspect the complete allowed field view.
  [G] Return exactly one state label inside <answer>...</answer>: A, B, C, or D.

USER, turn 1
  [P] P(a, b): a supplies materials that b can be used with.
  [B] Forward (1 -> 2): a := Item 1 (visible fields := description_json); b := Item 2 (visible fields := description_json).
      Reverse (2 -> 1): a := Item 2 (visible fields := description_json); b := Item 1 (visible fields := description_json).
  [D] Item 1.description_json: <Item 1 field content>
      Item 2.description_json: <Item 2 field content>
  [O] Select the single mutually exclusive joint outcome under [E] and [U]:
      A = Neither direction is established (00): P(Item 1, Item 2)=FALSE and P(Item 2, Item 1)=FALSE.
      B = ONLY Forward (1 -> 2) is established (10): P(Item 1, Item 2)=TRUE and P(Item 2, Item 1)=FALSE.
      C = ONLY Reverse (2 -> 1) is established (01): P(Item 1, Item 2)=FALSE and P(Item 2, Item 1)=TRUE.
      D = BOTH directions are established (11): P(Item 1, Item 2)=TRUE and P(Item 2, Item 1)=TRUE.

ASSISTANT prefix [A] (non-thinking single-step readout; trailing newline required for single-letter A/B/C/D)
  <think>

  </think>

  <answer>
  
```

- **读出与守卫**：`TRUE/FALSE` 读出使用 `[A]=<answer>`（`M_valid≈0.9999`）；单字母多选 `A/B/C/D` 或 `0/A..H` 须在 `<answer>` 后加换行（`[A]=<answer>\n`），否则 `Qwen3.5-9B` 会将约 `84%` 质量压在 `\n` 上（`M_valid≈0.15`）并翻转 argmax。从下一 Token top-20 logprobs 提取目标标签归一化；$M_{\text{valid}} < m_{\min}$（如 $0.90$）或缺失标签时标为异常并强制回退，不静默判假。
- **OP-01b（多路选优）**：`[G]` 改用单字符候选编号（`0`=None，`A..H`=至多 8 候选），防多 Token ID 切分，沿用 `[A]=<answer>\n` 单步读出。

### 3.3 Reranker 与 Embedding 边界

- **Cross-Encoder Reranker（`Qwen3-Reranker-8B`、`bge-reranker-v2-m3`）**：
  - **不支持原生 4 态/选优 `Choice`**：输出头固定为二元 `yes/no` logit 差或单标量，且 Join 模板中 `<Query>` 含 `Left`、`<Document>` 含 `Right`，交换方向无法跨正反复用 `<Query>` 前缀。
  - **合法辅助角色**：固定左锚点时可复用 `<Query>` 前缀做低成本候选粗排（Pre-ranker），为 OP-01 提供候选组 $\{s_1, \dots, s_k\}$；截断遗漏计入 FN。
- **双塔 Embedding（`Qwen3-Embedding-8B`、`bge-m3`）**：
  - **不支持原生 4 态/选优 `Choice`**：双塔独立编码缺乏跨记录交互注意力，无法建模方向性联合相关性。
  - **合法辅助角色**：大规模自连接前置 $O(n)$ 向量召回/分块，缩小送入 OP-01 的无序对集合；编码费用与召回 FN 完整入账。

### 3.4 跨模型实现对照总表

| 模型结构与实例 | 4 态 `Choice` | 多路选优 `Choice` | 相对 Baseline 变化 | `[D]` 复用机制 | 校准与回退 |
|---|---|---|---|---|---|
| **云端 DM** `gemini-decision-1` | 原生支持 | 原生支持（`tagged`） | 2 次 `noul` → 1 次 `choice`；与 `Shared-2B` 分离结构增益 | 单请求 `input` 共享编码 | 必须校准；回退单/双边 `noul` 或强模型 |
| **本地 DM** `Tacit-9B` | 原生支持 | 原生支持 | 2 次 `yes_no` → 1 次 4 态前向，0 解码 Token | 单次前向共享 + vLLM Prefix Cache | 必须校准；支持同模型 `adaptive CoT` |
| **通用 LLM** `Qwen3.5-9B` / `27B` | 协议模拟（`[A]` 单步） | 协议模拟（单字符标签） | 2 次前向 → 1 次前向；相比 `Shared-2B` 省 1 次调度与后缀 | 单次前向共享 / Radix Cache | 监控 $M_{\text{valid}}$；需校准；回退逐对或 thinking |
| **Reranker** `Qwen3-Reranker-8B` / `bge-reranker-v2-m3` | 不支持 | 仅逐项打分排序 | 非算子本体；仅作固定锚点前置粗排 | 同左锚点复用 `<Query>`，正反不共享 | 非校准概率；截断遗漏计入 FN |
| **Embedding** `Qwen3-Embedding-8B` / `bge-m3` | 不支持 | 仅向量近邻召回 | 非算子本体；仅作大规模前置召回 | 记录编码 $O(1)$ 次全表复用 | 弱相似信号；召回漏检计入 FN |

---

## 4. 闭合执行流程、概率与成本模型

```mermaid
flowchart TD
    IN["同表记录集合 R (|R| = n)"] --> SPLIT{"记录对类型"}
    SPLIT -->|"对角对 (a, a)（若契约保留）"| DIAG["直接单边判断 (noul / 逐对 LLM)"]
    SPLIT -->|"非对角无序对 {a, b} (M = n(n-1)/2)"| JOINT["OP-01: 4 态联合 Choice -> 输出 q(00), q(10), q(01), q(11)"]
    JOINT --> GUARD{"读出有效且无接口失败?"}
    GUARD -->|"否"| FB_BOTH["回退：双边独立判断 (a→b) 与 (b→a)"]
    GUARD -->|"是"| MARG["边缘化与独立校准: p_hat(1→2)=Cal(q10+q11), p_hat(2→1)=Cal(q01+q11)"]
    MARG --> DEC["按 (L_FP, L_FN) 比较单边提交风险与局部复核期望收益"]
    DEC -->|"单边低风险"| COMMIT["直接提交该定向边 (TRUE / FALSE)"]
    DEC -->|"单边高不确定/高风险"| FB_ONE["局部单边复核（仅复核分歧方向）"]
    DIAG --> ASM["汇总全部有序边 / 组装多路绑定结果"]
    FB_BOTH --> ASM
    COMMIT --> ASM
    FB_ONE --> ASM
```

### 4.1 概率校准与局部复核判据

- **边缘化与校准**：互斥 4 态仅保证 $\sum q(y)=1$ 自洽，不保证边缘分数 $\tilde{p}_e$ 校准；需经独立校准集或有预算在线校准得到 $\hat{p}_e = f_{\text{cal}}(\tilde{p}_e, \mathbf{x})$（并显式处理跨谓词先验漂移）。
- **单边风险决策**：对定向边 $e \in \{(1\to 2), (2\to 1)\}$，在误差权重 $(L_{\mathrm{FP}}, L_{\mathrm{FN}})$ 下：
  $$
  \tau^* = \frac{L_{\mathrm{FP}}}{L_{\mathrm{FP}} + L_{\mathrm{FN}}}, \qquad R_{\text{commit}}(\hat{p}_e) = \min\bigl(L_{\mathrm{FP}}(1-\hat{p}_e),\, L_{\mathrm{FN}}\hat{p}_e\bigr).
  $$
  仅当单边复核预期风险下降超过折算成本 $\lambda c_v$，即 $R_{\text{commit}}(\hat{p}_e) - R_{\text{ver}}(\hat{p}_e) > \lambda c_v$ 时，触发该分歧方向的**局部单边复核**（相比整对回退最多再降一半回退成本）。
- **多路绑定加权**：多路连接中一条假/漏边会放大为多条最终绑定误差，需结合选优分布与估计扇出按贡献分配复核预算。

### 4.2 成本模型与回本边界

设表规模为 $n$，非对角无序对 $M = \binom{n}{2}$（$2M$ 条非对角有序边），省略两侧一致的对角边：
$$
C_0 = 2M \cdot c_0, \qquad C_{\mathrm{op}} = H + M \cdot c_{\mathrm{joint}} + (2M \cdot r_{\mathrm{edge}}) \cdot c_v.
$$
- **回本条件**：单对边际节省 $\Delta c_{\text{pair}} = 2c_0 - c_{\mathrm{joint}} - 2 r_{\mathrm{edge}} c_v > 0$，且规模 $M > H / \Delta c_{\text{pair}}$。
- **分结构成本拆解**：
  - **DM（`gemini-decision-1`）**：$2c_0$ = 2 请求 + 2 次 `[D]` 编码 + 2 `noul` 头；`Shared-2B` = 1 请求 + 1 次 `[D_{\cup}]` 编码 + 2 `noul` 头；$c_{\mathrm{joint}}$ = 1 请求 + 1 次 `[D_{\cup}]` 编码 + 1 个 4 态 `choice` 头。同列长文本且 $r_{\mathrm{edge}}$ 低时，$c_{\mathrm{joint}}/(2c_0) \to 0.5\times$。
  - **本地 LLM / `Tacit-9B`**：同步记录加权 Token 与 Prefix Cache 开/关条件下的真实配对墙钟及 GPU 设备秒。

---

## 5. 验证矩阵、优势区间假说与失效边界

### 5.1 对照与消融矩阵（主力模型：`gemini-decision-1`、`Tacit-9B`、`Qwen3.5-9B`）

| 编号 | 名称 | 说明 | 检验目的 |
|---|---|---|---|
| `Ref` | 冻结参考标注 | 27B 协议全量逐对标签 | 统一评估 FP/FN、期望效用、Exact 4-state Match 与校准 |
| `B0` | 同模型逐对 Baseline | DM 逐对 `noul` / LLM 逐对二元判断 | 主基线 |
| `B1` | 同模型 `Shared-2B` | DM 单 `input` 双 `noul` / LLM 共享前缀双分支 | 分离缓存/输入共享收益与联合结构收益 |
| `B2` | 槽位交换诊断组 | 互换 `Item 1`/`Item 2` 运行 OP-01 | 量化位置偏置与正反对称性误差 |
| `OP-01a` | 2-way 4 态联合 Choice | 无回退 / 单边局部复核 / 整对复核（含静态 vs 在线校准） | 检验二路自连接质量—成本前沿 |
| `OP-01b` | 多路选优展开 | 选优 `choice` + 局部闭合 vs 无序逐对展开（`D/V-chain` 等） | 检验多路自连接展开裁剪收益 |

### 5.2 优势区间假说与失效边界（结合 D 集探索更新）

| 主轴维度 | 优势区间（含 D 集初步证据） | 失效边界与防护 |
|---|---|---|
| **文本长度与字段重叠** | 中长文本且同列自连接（$C_L = C_R$）：`[D]` 占比高，编码减半收益单调扩大（长文本 Token 降至 `0.62–0.64×`） | 极短文本（固定模板占比高）或异列自连接（$C_{\cup}$ 膨胀），节省收窄 |
| **接口计费与 `Shared-2B` 竞争边界** | (1) 本地单前向模型（`Shared-2B` 无法减半前向时）；(2) 按 `question` 数计费或短文本 DM；(3) 显式需要联合分布 $q(11)$ 与单边局部复核 | 支持单 `input` 多 `noul` 且按 Token 计费的云端 DM（如 `gemini-decision-1`）上，2-way `Shared-2B` 仅比 4 态多约 `4.6%` Token 却无 softmax 过自信误差，往往占据二路自连接 Pareto 前沿 |
| **稀疏度与关系形态** | 强能力 DM（`gemini-decision-1`）在**稀疏（`Q063`）与稠密比较（`Q064`）**上均可保持高判别力（`AUC≈0.94–0.95`）；校准后在 `Q064` 与 `B0` 等质量降本 | 原始 4 态 softmax 竞争在稀疏边界负例上易偏激进（`Q063` 未校准 FP 升高），需校准或单边复核；弱小模型在稠密比较题上连 `B0` 都不成立 |
| **模型能力与位置偏置门槛** | `B2` 槽位交换首项偏置低、支持中性槽位角色间接绑定的强 DM（`gemini-decision-1` 偏置 `+0.016/+0.064`） | 9B 级模型（`Tacit-9B`、`Qwen3.5-9B`）从 `Left/Right` 切至 `Item 1/Item 2` 时出现严重首项偏置（`+0.20–+0.36`）与 AUC 显著下滑；**部署前可用小样本 `B2` 槽位交换作适用门控** |
| **多路自连接规模（`OP-01b`）** | **DM 跨规模稳定优势区**：`k` 候选组内选优在云端 DM 与本地蒸馏 DM（`Tacit-9B`）上均显著优于通用 LLM，兼顾正例 Top-1/2 命中与全负跳过 | 无约束状态数呈 $2^m$ 增长且接口有选项上限；高密度多匹配组内选优概率摊薄，必须配合阶段 2 独立验证 |

---

## 6. 历史探索审计（E07）

早期探索（[提案汇总 §一.1](../../discussions/2026-11-30-physical-operator-zoo.md#实证探索与冻结验证结果e07--qwen35-9b)，代码 `experiments/e07-operator-zoo/src/ops/op01_self_join_joint_choice.py`）**不直接继承结论**，协议偏差如下：
1. **缺少 DM 原语**：仅测了通用 LLM（`Qwen3.5-9B`），未实现 `gemini-decision-1` 或 `Tacit-9B` 原生 `choice` vs `noul`；
2. **Prompt 未对齐规范**：4 态 `SYSTEM` 遗漏 `[U]`、混放 `[O]`，未使用 `[A]` 单步强制读出；
3. **算子未闭环**：未实现单边局部复核，也未实现多路选优展开（`OP-01b`）；
4. **静态校准漂移**：直接将 `D_train` 混合 Platt 校准器无调整迁移至 `V-query`，导致 `(1,5)` 非对称阈值错位。

---

## 7. 开发集 D 初步探索实证（2026-12-01，非冻结验证）

> 以下测量严格限定于开发集 `D`（`Q063 D_train_A` 190 对 / 18 正边，`Q064 D_cal` 190 对 / 184 正边；零接触 `V` 实体与 `V` 谓词），校准采用实体隔离 5-fold OOF Platt。用于界定优势空间与修正设计，不替代后续正式冻结验证。

### 7.1 三模型二路自连接头对头对比（`B0` vs `Shared-2B` vs `OP-01a J4`）

| 任务 | 模型 | B0 AUC | S2B AUC | J4 AUC | B0 $L(1,1)$ | S2B $\Delta L(1,1)$ | J4_cal $\Delta L(1,1)$ | S2B $\Delta L(1,5)$ | J4_cal $\Delta L(1,5)$ | Token 比（S2B / J4） | 墙钟比（S2B / J4） | `B2` 一致率 / 首项偏置 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Q063` | `gemini-decision-1` | 0.9695 | **0.9756** | 0.9538 | 0.0263 | **+0.0000** | +0.0158 | **-0.0395** | -0.0053 | 0.718× / **0.685×** | **0.541×** / **0.541×** | **93.3%** / `+0.016` |
| `Q063` | `Tacit-9B`（本地 DM） | 0.9342 | 0.7741 | 0.7641 | 0.1711 | -0.0395 | -0.1237* | -0.1789 | -0.3447* | 1.127× / **0.729×** | 1.071× / **0.720×** | 66.7% / `+0.201` |
| `Q063` | `Qwen3.5-9B`（`<answer>\n`） | 0.9018 | 0.6880 | 0.7327 | 0.3632 | -0.1816 | -0.3158* | -0.2289 | -0.4237* | 1.052× / **0.633×** | 1.026× / **0.611×** | 36.7% / `+0.350` |
| `Q064` | `gemini-decision-1` | 0.9480 | 0.9453 | 0.9397 | 0.1289 | **+0.0026** | **+0.0026** | **-0.0500** | **-0.0211** | 0.721× / **0.688×** | **0.539×** / **0.544×** | **76.7%** / `+0.064` |
| `Q064` | `Tacit-9B`（本地 DM） | 0.9312 | 0.8606 | 0.8571 | 0.1500 | +0.0921 | +0.1026 | +0.0895 | -0.0316 | 1.129× / **0.733×** | 1.089× / **0.767×** | 40.0% / `+0.350` |
| `Q064` | `Qwen3.5-9B`（`<answer>\n`） | 0.5252 | 0.6313 | 0.6138 | 0.5000 | -0.1158 | -0.0079 | +0.3079 | -0.2079 | 0.989× / **0.594×** | 0.962× / **0.567×** | 46.7% / `+0.356` |

- `*` 负结果说明：`Tacit-9B` 与 `Qwen3.5-9B` 在 `Q063` 上 `J4_cal` 的低损失源于 `B0_raw` 误报高而 `J4_cal` 退化为全判负（`FP=0, FN=18, F1=0.000`）；对照校准后的 `B0_oof_cal`（`Tacit-9B`: `AUC=0.927, F1=0.261`），9B 模型在 `J4` 下判别力实际下滑。
- **单边局部复核 vs 整对回退（`gemini-decision-1`）**：`Q063`（`risk_thr=0.20`）单边复核 `7.4%`（`~0.758×`）vs 整对 `14.7%`（`~0.832×`），同达 $\Delta L=-0.0026$；`Q064`（`risk_thr=0.30`）单边复核 `16.6%`（`~0.853×`）vs 整对 `24.7%`（`~0.935×`），同达 $\Delta L=+0.0000$。
- **长度分档（`short → med → long`）**：`gemini-decision-1` 的 `J4` Token 比单调下降（`Q063`: `0.750× → 0.693× → 0.641×`；`Q064`: `0.766× → 0.711× → 0.633×`），且长文本上 `J4 AUC` 达 `0.983–0.986`。

### 7.2 `OP-01b` 多路选优初步探针（`Q063 D_train_A`，40 自然 `k=4` 组：6 含正 / 34 全负）

| 模型 | 含正组 Top-1 命中 | 含正组 Top-2 命中 | 全负 vs 含正 `p_none` 均值 | 全负识别 `None_AUC` |
|---|---:|---:|---:|---:|
| `gemini-decision-1` | **5/6 (83.3%)** | **6/6 (100.0%)** | **0.735 vs 0.417** | **0.828** |
| `Tacit-9B`（本地 DM） | **4/6 (66.7%)** | **6/6 (100.0%)** | **0.548 vs 0.348** | **0.775** |
| `Qwen3.5-9B`（`<answer>\n`） | 1/6 (16.7%) | 3/6 (50.0%) | 0.326 vs 0.192 | 0.716 |

### 7.3 阶段性结论与待深挖方向

1. **证伪旧 E07 泛化**：`Q064` 稠密比较并非 OP-01 天生失效区，而是 9B 通用 LLM 能力不足；强 DM（`gemini-decision-1`）在 `Q064` 上 4 态校准后可与 `B0` 等质量降本 `~31%` Token / `~46%` 墙钟。
2. **明确 DM 二路竞争格局**：云端 DM 支持单 `input` 多 `noul`，使 `Shared-2B` 成为 2-way 极强竞争基线；下一步需按 **Tokens per Success / Tokens per Expected Success Probability** 统一视角量化 `Shared-2B`、4 态 `choice`、反对称 3 态裁剪及改进提示词的真实效率前沿。
3. **聚焦 `OP-01b` 多路优势**：DM（含本地 `Tacit-9B`）在多路选优上优势突出，下一步扩展至 `k ∈ {2, 4, 8}` 与派生多路任务（`D-chain` / `D-star`），寻找最优批大小 $k^*$ 与端到端 `Tokens per True Join Tuple`。
