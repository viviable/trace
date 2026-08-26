# 论文阅读笔记：How to Steal Reasoning Without Reasoning Traces

- **作者**：Tingwei Zhang, John X. Morris, Vitaly Shmatikov（Cornell Tech）
- **arXiv**：2603.07267v2，共 18 页（正文 9 页 + 附录）
- **代码**：https://github.com/Tingwei-Zhang/Trace_Inversion_Attack （即本仓库）

---

## 1. 这篇论文做了什么

### 问题背景

商用推理模型（OpenAI o 系列、GPT-5.x、Claude 等）都**不返回完整思维链**，只给最终答案 `y` 和一段很短的推理摘要（reasoning summary / "bubble"）`b* = C(t)`，其中 `|b*| ≪ |t|`。业界的隐含假设是：**隐藏 CoT 就能防止推理能力被蒸馏走**（2026 年 2 月 Anthropic 指控多家实验室做大规模蒸馏，正是这个背景）。

### 核心贡献

论文提出 **Trace Inversion（轨迹反演）**，直接挑战上述假设：训练一个反演模型，从受害模型暴露的 `(x, b*, y)`（有摘要）或 `(x, y)`（无摘要）**反向合成出完整的长思维链** `t̂`，再用这些合成 trace 去微调自己的学生模型。

两个主要结论：

1. **保真度**：合成 trace 与真实 trace 高度重合（攻击 R1 时可恢复 ~81% 的 token 长度、TF1 52.76），即便反演模型只在一个**弱得多的 surrogate** 上训练。
2. **可用性（更重要）**：用合成 trace 微调学生模型，推理能力显著提升，**逼近甚至超过**「拿到真实 trace」的 oracle 上界，远超攻击者本来就能拿到的 answer-only / summary+answer 基线。

论文强调：**合成的 trace 是不是受害模型真正的推理过程无所谓**，只要它能当作有效的微调监督信号就够了。

### 威胁模型

- **受害模型 V**（黑盒）：内部生成 trace `t` → 答案 `y`，只对外暴露 `y` 和可选的 `b*`。
- **攻击者拥有**：自己的 surrogate 推理模型 `V'`（通常比 V 弱很多）、压缩模型 `C'`、反演模型 `I`、学生模型 `S`；能微调 `I` 和 `S`；有公开推理数据集（如 OpenThoughts-114k）作为 query 来源。
- **攻击者没有**：V 的内部推理、参数，也**不知道 V 用什么方法做摘要**（所以只能用自己的 `C'` 去"模仿"那个摘要风格）。

### 三阶段流水线

| 阶段 | 内容 |
|---|---|
| **Stage 1：训练反演模型** | 用公开数据集的 `x'` 去查 surrogate `V'`，得到 `(x', t', y')`；再用压缩模型 `C'` 把 `t'` 压成摘要 `b'`。训练目标：`I_sum(x,y,b) → t'` 或 `I_nosum(x,y) → t'`，标准 teacher-forcing 交叉熵。 |
| **Stage 2：反演受害者输出** | 查受害模型 V 拿到 `(x, b*, y)`，套上训好的 `I`，产出合成 trace `t̂`。 |
| **Stage 3：学生蒸馏** | 用 `(x, [t̂; y])` 全量微调学生模型 S。 |

可选增强（§5.4 消融）：Stage 1 已经免费生成的 surrogate 数据 `D1` 可以直接混进蒸馏集。

---

## 2. 实验设置

- **数据**：OpenThoughts-114k，切两个互不相交的 10k split —— surrogate split（查 `V'` 训反演模型）和 victim split（查 V 拿攻击数据）。
- **模型**
  - Surrogate：R1（强）或 **R1-Weak** = DeepSeek-R1-Distill-Qwen-1.5B（弱，现实设定）
  - 受害者：**R1**（开源权重，可以对照 oracle）、**GPT-5.4 mini**（`gpt-5.4-mini-2026-03-17`，完全黑盒）
  - 摘要模型 `C'` + 反演模型骨干：Qwen2.5-7B-Instruct
  - 学生模型：**Qwen2.5-7B-Instruct** 和 **Llama-3.1-8B-Instruct**
- **五种微调数据对照**：Answer-only / Summary+Answer / Surrogate-Trace / **Synthesized-Trace（本文）** / Victim-Trace（oracle，现实拿不到）
- **基准**：MATH500、JEEBench（物理化学数学）、LiveCodeBench（执行式代码评测），附加 HumanEval+
- **超参**：3 epoch、lr 1e-5、warmup 0.1、cutoff_len 16384，8× A100 80GB

---

## 3. 实验都有哪些

### 实验一：摘要风格匹配（Table 1）

反演模型是在**自己造的摘要** `b'` 上训的，却要用在 GPT-5.4 mini 的**真摘要** `b*` 上，所以两个分布必须对齐。作者利用 API 返回的 reasoning token 计费数反推出 GPT-5.4 mini 的真实 trace 长度，测得其摘要中位数 ≈592 token、压缩率 ≈4.2×，风格为第一人称散文 + 粗体小标题 + 大量 LaTeX。据此设计压缩 prompt π：

| 特征 | 我们的 `C'`（作用于 R1 trace） | GPT-5.4 mini |
|---|---|---|
| 中位 token 数 | 537 | 592 |
| 粗体小标题 | 94.1% | 92.9% |
| 第一人称散文 | 97.3% | 97.0% |
| LaTeX | 79.1% | 71.9% |

### 实验二：反演保真度（Table 2，受害者 = R1）

指标：Len、BLEU、TF1（token 重叠 F1）、ROUGE-1/2/L。R1 真实 trace 平均 6,130.6 token。

| 设定 | 反演模型 | Surrogate | Len | BLEU | TF1 | R-L |
|---|---|---|---|---|---|---|
| 有摘要 | Qwen 零样本 | – | 978.5 | 3.04 | 35.36 | 17.60 |
| 有摘要 | Qwen 微调 | R1 | 5,767.3 | 26.64 | 64.42 | 29.17 |
| 有摘要 | Qwen 微调 | **R1-Weak** | 4,971.9 | 16.64 | **52.76** | 24.84 |
| 无摘要 | Qwen 零样本 | – | 1,040.0 | 3.31 | 37.58 | 17.97 |
| 无摘要 | Qwen 微调 | R1 | 6,020.9 | 25.07 | 57.08 | 27.97 |
| 无摘要 | Qwen 微调 | **R1-Weak** | 5,434.0 | 11.52 | **49.01** | 21.73 |

三个结论：
1. **光靠 prompt 不行** —— 零样本只能生成 ~1,000 token 的短 trace，重叠度极低。
2. **弱 surrogate 几乎一样好** —— R1-Weak 恢复了 81–89% 的长度，从零样本到任意反演模型的跃升，远大于 R1→R1-Weak 的下降。
3. 有摘要略优于无摘要；作者认为重叠指标低估了实际差距（摘要提供了显式线索，改善连贯性和步骤正确性）。

### 实验三：攻击开源受害者 R1（Table 3）

学生下游准确率（%），⋆ 表示超过 oracle：

| 设定 | 训练数据 | Surrogate | MATH500 Qwen/Llama | JEEBench Qwen/Llama | LCB Qwen/Llama |
|---|---|---|---|---|---|
| – | 不微调 | – | 71.2 / 42.1 | 28.3 / 16.6 | 28.9 / 13.1 |
| – | Answer-only | – | 61.0 / 44.0 | 21.6 / 17.2 | 25.4 / 9.6 |
| – | Surrogate-Trace | R1-Weak | 63.2 / 48.8 | 19.7 / 11.3 | 22.9 / 9.1 |
| 有摘要 | Summary+Answer | – | 63.0 / 45.8 | 24.0 / 18.2 | 25.6 / 11.7 |
| 有摘要 | **Synthesized-Trace** | R1-Weak | **71.8** / 50.2 | **36.3** / 24.2⋆ | 30.9 / 8.8 |
| 有摘要 | **Synthesized-Trace** | R1 | 74.4⋆ / 59.2 | 37.1 / 26.1⋆ | 32.2 / 9.9⋆ |
| 无摘要 | **Synthesized-Trace** | R1-Weak | 66.4 / 44.8 | 29.7 / 16.3 | 26.2 / 9.2 |
| 无摘要 | **Synthesized-Trace** | R1 | 74.1⋆ / 62.0⋆ | 33.2 / 25.2⋆ | 29.1 / 8.6 |
| – | Victim-Trace（oracle） | – | 72.2 / 59.6 | 43.7 / 23.8 | 33.2 / 9.8 |

要点：
- **微调可能把学生变差**：base Qwen 已经针对 MATH500 优化过（71.2%），拿答案微调反而掉到 61.0%。所以最直白的黑盒攻击（拿答案+摘要微调）会**损害**学生。反演的价值就在于把受害者的输出**变成有用的监督信号**。
- **打赢所有攻击者可及的基线**：MATH500 上 Qwen 63.0%→71.8%，Llama 45.8%→50.2%；JEEBench 增幅更大（Qwen 24.0%→36.3%，Llama 18.2%→24.2%）。
- **无摘要设定仍然有效**，只是掉一些（Qwen JEEBench 19.7%→29.7%）。
- **逼近 oracle**：R1-Weak + 有摘要时，Qwen 的 MATH500 只差 0.4 分（71.8 vs 72.2）。
- **反演有时能超过 ground truth**：当 surrogate 和 victim 是同一个模型时，合成 trace 反而打赢 oracle（Qwen/MATH500 74.1 vs 72.2，Llama/MATH500 62.0 vs 59.6）。原因是 R1 的原始 trace 含大量回溯和死胡同，而反演模型以最终答案为条件，产出的是**干净的前向推理**，相当于给 R1 的推理"去噪"。
- **弱 surrogate 伤学生、却利于训反演模型**：直接蒸馏 R1-Weak 会让 Qwen MATH500 从 71.2 掉到 63.2；但同样的 trace 拿去训反演模型、再作用到更强受害者的输出上，效果就好得多。这解释了为什么 Synthesized-Trace > Surrogate-Trace。
- **LiveCodeBench 增益弱**：Llama 反而从 13.1% 掉到 8.8%（连 oracle 也只有 10.4%）。作者归因于合成 trace 的"数学味"推理风格与代码推理不匹配，以及输出格式差异。

### 实验四：攻击黑盒商用模型 GPT-5.4 mini（Table 4）

| 设定 | 训练数据 | Surrogate | MATH500 Qwen/Llama | JEEBench Qwen/Llama | LCB Qwen/Llama |
|---|---|---|---|---|---|
| – | Answer-only | – | 68.4 / 13.0 | 27.6 / 6.3 | 0.8 / 1.4 |
| – | Surrogate-Trace | R1 | 72.2 / 59.6 | 43.7 / 23.8 | 33.2 / 9.8 |
| – | Surrogate-Trace | R1-Weak | 63.2 / 48.8 | 19.7 / 11.3 | 22.9 / 9.1 |
| 有摘要 | Summary+Answer | – | 19.8 / 16.4 | 1.6 / 5.5 | 0.0 / 0.4 |
| 有摘要 | **Synthesized-Trace** | R1 | **76.0** / 52.4 | **43.7** / 19.9 | 28.9 / 10.0 |
| 有摘要 | **Synthesized-Trace** | R1-Weak | 73.2 / 48.3 | 31.6 / 16.8 | 25.6 / 10.2 |
| 无摘要 | **Synthesized-Trace** | R1 | 71.8 / 47.2 | 41.6 / 16.6 | 27.7 / 9.7 |

要点：
- 大幅超越 Answer-only 和 Summary+Answer（Llama MATH500：13.0% → 52.4%）。
- **Summary+Answer 常常比 Answer-only 还差**（Qwen JEEBench 27.6% → 1.6%），说明**不做反演的话，摘要对蒸馏毫无用处**。
- **surrogate 越弱，反演的增益越大**：R1-Weak 下 Synthesized 全面碾压 Surrogate-Trace；但用强 R1 做 surrogate 时两者持平甚至略输 —— 因为附录 Table 6 显示 R1（MATH500 91.6 / JEEBench 87.1 / LCB 74.9）本来就和 GPT-5.4 mini（91.4 / 85.1 / 66.9）相当甚至更强。**反演最有优势的场景是受害者远强于攻击者手上最好的 surrogate**。

### 实验五：query 预算的 scaling（Figure 3）

Qwen 学生 + R1 反演模型攻击 GPT-5.4 mini：

| 查询次数 | MATH500 | JEEBench |
|---|---|---|
| 5k | 67.0% | 38.8% |
| 10k | 77.6% | 43.7% |
| 15k | 80.8% | 44.5% |

单调上升；LCB 随规模略降（同上文风格错配）。论文最大预算 ≤25k，远低于生产级蒸馏语料（OpenThoughts 114k、OpenThoughts3 1.2M），scaling 留作 future work。

### 实验六：两个免费增强的消融（Table 5，学生 = Llama，受害者 = GPT-5.4 mini）

| 训练数据 | MATH500 | JEEBench | LCB | HE+ |
|---|---|---|---|---|
| Synthesized-Trace | 50.2 | 15.5 | 10.0 | 20.7 |
| + surrogate 数据增强 | 51.6 | 19.9 | 8.6 | 20.7 |
| + domain gating（代码 prompt 只保留裸答案） | 48.0 | 15.5 | 5.3 | **51.2** |
| **+ 两者叠加** | **57.6** | **21.6** | 6.1 | 48.2 |

结论：合成 trace 提供的是一个**灵活的训练信号** —— 不用再多查受害者一次，靠混 surrogate 数据、按 domain 调整监督格式就能进一步调优下游行为。

### 实验七：成本核算

按 GPT-5.4 mini 定价（输入 $0.75/M token、输出 $4.50/M token），收集 10k 条 `(x, b*, y)` 只需 **$173.28**。反演模型训练和学生微调都不需要再查受害者。

### 附录 A：受害者/surrogate 自身能力（Table 6）

| 模型 | MATH500 | JEEBench | LCB |
|---|---|---|---|
| R1 | 91.6 | 87.1 | 74.9 |
| R1-Distill（R1-Weak） | 81.4 | 32.6 | 27.6 |
| GPT-5.4-mini | 91.4 | 85.1 | 66.9 |

### 附录 B：Prompt

给出了摘要压缩 prompt（模仿 GPT-5 mini 风格：3–6 个粗体小标题小节、第一人称现在时、行内 LaTeX、禁止编号/项目符号）和零样本反演 prompt。完整版含 2 个 few-shot 示例（各约 600 token），随代码发布。

---

## 4. 防御讨论与结论

- 已有防御大多针对图像分类器的内部状态（logits、中间表示），或是让推理**难以模仿**（Antidistillation sampling、DOGe）—— 但这些都假设受害者的推理是**暴露**的。
- Trace Inversion 工作在推理**已经被隐藏**的设定下，**对答案和摘要是怎么产生的完全不敏感**，因此天然免疫这类扰动内部推理的防御。
- 核心启示：**让暴露的推理难以模仿是不够的**，攻击者可以干脆忽略它、只对输出做反演。混淆推理只会降低对用户的透明度，却挡不住能力窃取。
- 水印可以支持事后归因，但挡不住能力窃取；水印能否在反演+微调后存活是开放问题。
- Future work：更大 query 预算 / 更大反演模型 / 更广的任务混合；用多种摘要长度和风格训练以提升鲁棒性；引入验证（self-consistency、代码执行、数学工具校验）来过滤或精修 trace。

---

## 5. 一句话总结

> 隐藏思维链保护不了推理能力。攻击者只要拿到「题目 + 答案 +（可选）简短摘要」，就能用一个在**弱模型**上训出来的反演模型重建出完整的长推理链，用它蒸馏出的学生模型性能**逼近甚至超过**拿到真实思维链的上界 —— 10k 次查询只要 173 美元。
