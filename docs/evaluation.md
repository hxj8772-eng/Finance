# 项目评测说明

本文是 `evaluation.md` 的中文阅读版，保留面试和理解项目最重要的评测方法、指标、结论与复现入口。逐 Sprint 的完整实验审计记录仍保留在英文原文中，数值以原始评测产物为准。

## 评测目标与数据集

项目使用两套数据，承担不同职责：

| 数据集 | 规模 | 用途 | 最终结果 |
|---|---:|---|---|
| 内部 SEC 10-K | 61 组问答，覆盖 AAPL / MSFT / TSLA 2023 财年，共 249 个 Qdrant chunks | 评估图流程和 prompt 改动是否引入回归 | Faithfulness 0.811、Answer Relevancy 0.834、Context Precision 0.747 |
| FinanceBench | 150 道问题，覆盖 32 家公司；语料约 6.8 万个来自 10-K PDF 的 Qdrant chunks | 外部基准，检验系统泛化能力 | 校准后的正确性评测为 72.7%（109/150）；排除 9 道数据集错误后为 77.3%（109/141） |

FinanceBench 的 **72.7% 是答案正确性通过率**，不是 Recall 或 Hit@K：在 150 道题中，109 道被正确性 Judge 判为通过。

## 评测方法

每次完整评测会并行使用三类评估器：

- **RAGAS**：评估 Faithfulness、Answer Relevancy、Context Precision、Context Recall。
- **DeepEval**：评估 Faithfulness、Contextual Recall、Contextual Precision、Answer Relevancy。
- **自定义 LLM 正确性 Judge**：将回答与标准答案对照，输出通过/不通过。

RAGAS 和 DeepEval 默认使用 gpt-4o-mini。正确性 Judge 使用 Claude Sonnet 4.6 和 v2 prompt；在 89 道人工标注校准题上，Cohen's κ 为 0.932，另有 15 道 holdout 题。旧版 gpt-4o-mini 正确性 Judge 的 κ 只有 0.490，因此历史结果需要结合 Judge 版本解读：系统 V1 在校准后由旧 Judge 下的约 46% 变为 68%。

注意：RAGAS / DeepEval 的指标用于分析生成忠实度和检索质量；72.7% 则来自独立的答案正确性评测。它们不是同一个指标，不能互相替代。

## FinanceBench 主要结果

校准后的 Judge 下，关键版本结果如下：

| 版本 | 改动 | 正确率 | 变化 |
|---|---|---:|---:|
| V1 重新评测 | 系统不变，只更换为校准后的 Judge | 68.0%（102/150） | 评测口径校正 |
| Sprint 7.15 | 年份规则、分解 prompt/上限、幻觉检查模型和路由 prompt 等改进 | 73.3%（110/150） | 比 V1 高 5.3 个百分点 |
| Sprint 7.16 当前记录 | 增加 anti-refusal 与完整枚举 prompt 条款 | 72.7%（109/150） | 比上一版少 1 题；保留定向修复，但全量评测未提升 |

当前项目记录的最终版本为 **72.7%（109/150）**。定向小样本验证的提升没有完全转化为 150 题全量收益，说明局部有效不等于端到端整体提升。

按问题类型拆分（Sprint 7.16，κ=0.932）：

| 类型 | 正确题数 | 通过率 |
|---|---:|---:|
| Lookup（事实查询） | 59/86 | 68.6% |
| Multi-hop（多跳推理） | 11/13 | 84.6% |
| Calc（计算题） | 39/51 | 76.5% |

排除 Sprint 7.13 审计确认的 9 道 FinanceBench 数据错误后，actionable 通过率为 **109/141 = 77.3%**。对外描述时应同时交代分母和排除口径。

## RAGAS / DeepEval 指标变化

下表比较 V1 与 Sprint 7.16 当前版本：

| 指标 | V1 | Sprint 7.16 | 变化 |
|---|---:|---:|---:|
| 正确性（κ=0.932 Judge） | 68.00% | 72.67% | +4.67 个百分点 |
| RAGAS Faithfulness | 0.707 | 0.747 | +0.040 |
| RAGAS Context Precision | 0.733 | 0.661 | −0.072 |
| RAGAS Context Recall | 0.386 | 0.389 | 约持平 |
| DeepEval Faithfulness | 0.829 | 0.844 | +0.015 |
| DeepEval Contextual Precision | 0.768 | 0.752 | −0.016 |
| DeepEval Contextual Recall | 0.728 | 0.768 | +0.040 |
| DeepEval Answer Relevancy | — | 0.794 | 当前版本有记录 |
| 拒答率 | 7.3% | 6.7% | −0.6 个百分点 |

RAGAS 与 DeepEval 的 Recall 数值不同，是因为两者的指标定义、上下文组织和评分实现不同；应在同一评测器、同一数据与配置内比较趋势，不要把不同框架的绝对分数直接当成同一把尺子。

## 内部 SEC 61 题结果

评测语料为 AAPL / MSFT / TSLA 2023 财年真实 SEC 10-K，包含 249 个 chunks；评估模型为 gpt-4o-mini。

| 指标 | Sprint 6 基线 | 7a.v2 实体检索 | 7b Claude Sonnet 4.6 | 7.5 路由修复 |
|---|---:|---:|---:|---:|
| Faithfulness | 0.586 | 0.598 | 0.656 | 0.811 |
| Answer Relevancy | 0.645 | 0.662 | 0.707 | 0.834 |
| Context Precision | 0.568 | 0.586 | 0.627 | 0.747 |
| Context Recall | 0.555 | 0.607 | 0.634 | 0.738 |

最高收益来自路由 prompt 修复：失败案例分析发现，router 曾将约 40% 的低分问题误判为超出范围，导致检索流程根本没有执行。修复后四项指标都有明显提升。这说明检索质量之外，正确路由也是 RAG 成败的前置条件。

## 实验决策与可复现性

- 每次完整评测前先运行分层抽样的 n=30 dev-set。
- dev-set 在温度为 0 时仍出现约 ±3 题的自然波动：Δ 在 −3 到 +1 之间视为噪声；至少提升 2 题，或出现 −4 题及以上且有新的失败模式，才作为明确结论。
- 实验通过后才进入 full-eval；失败则通过 feature flag 回滚，并记录失败机制。项目记录中有多项实验在小样本看似有效、全量评测却回退，因此不能只报告局部结果。
- pipeline 结果文件记录 git SHA、配置 hash、Qdrant collection 状态、Judge 模型等运行快照；每题 review 文件将 pipeline、RAGAS、DeepEval 和 correctness 结果合并，便于定位失败。
- LLMFactory 记录模型调用用量，并生成单次运行的 token / 成本汇总。

文档记录的 FinanceBench pypdf 与 docling 对照中，pypdf 的 RAGAS Faithfulness 为 0.532、Answer Relevancy 为 0.384、Context Precision 为 0.529，拒答率 22.0%，pipeline 用时约 43 分钟；docling 对应为 0.417、0.301、0.521、29.3%，用时约 92 分钟。因此项目选择 pypdf 作为 canonical 解析路径。这个结果只适用于该次代码、配置和数据，不应泛化成 pypdf 永远优于 docling。

## 复现当前 FinanceBench 评测

以下命令对应文档记录的当前 canonical 配置。运行前需先准备好环境变量、模型凭证和 Qdrant collection：

```bash
EMBEDDING_PROVIDER=voyage \
EMBEDDING_MODEL=voyage-finance-2 \
EMBEDDING_DIMENSIONS=1024 \
RERANKER_ADAPTER_PATH=data/models/reranker_ft_v1 \
python tests/evaluation/run_financebench.py \
  --output tests/evaluation/eval_results/financebench_pypdf_voyage_tiered_ft_litellm_gen_v2.json \
  --collection financebench_corpus_pypdf_voyage_finance2 \
  --ragas-judge-model gpt-4o-mini \
  --deepeval-concurrency 6 \
  --flush-every 5

# 使用校准后的 Sonnet 4.6 + v2 prompt 重新评判正确性
python tests/evaluation/rejudge.py \
  --input tests/evaluation/eval_results/financebench_pypdf_voyage_tiered_ft_litellm_gen_v2.correctness.json \
  --parallelism 4
```

文档记录的端到端运行约需 90 分钟。若只测正确性，可增加 `--skip-ragas --skip-deepeval` 跳过多评估器面板；若任务中断，可在 pipeline 命令中增加 `--resume-pipeline`。重评并行度设为 4，是为了降低同时重评 150 条时触发 Anthropic 529 过载错误的风险。

## 面试时可以这样概括

“我用内部 SEC 61 题作为回归门禁，用 FinanceBench 150 题作为外部基准；RAGAS 和 DeepEval 用来观察检索上下文与回答质量，另用经过人工校准的 LLM Judge 衡量答案正确性。当前 FinanceBench 正确率是 72.7%（109/150），多跳题是 84.6%（11/13）。评测中也观察到小样本提升可能无法复现到全量，因此采用分层 dev-set、噪声门槛和 full-eval 决策。”

完整逐 Sprint 结果、失败实验和审计细节见英文原始记录 [evaluation.en.md](evaluation.en.md)；代码与记录不一致时，以实际评测产物为准。
