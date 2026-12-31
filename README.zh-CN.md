# FinanceBench RAG Agent

[English](README.en.md)

[![PyPI](https://img.shields.io/pypi/v/financebench-rag-agent.svg)](https://pypi.org/project/financebench-rag-agent/)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![LangGraph 0.6](https://img.shields.io/badge/LangGraph-0.6-green.svg)](https://github.com/langchain-ai/langgraph)
[![Tests](https://img.shields.io/badge/tests-347%20passing-brightgreen.svg)]()
[![FinanceBench](https://img.shields.io/badge/FinanceBench-72.7%25%20pass-blue.svg)]()
[![CI](https://github.com/Rishabhmannu/financebench-rag-agent/actions/workflows/smoke-install.yml/badge.svg)](https://github.com/Rishabhmannu/financebench-rag-agent/actions/workflows/smoke-install.yml)
[![Docker image](https://img.shields.io/badge/GHCR-image-2496ED?logo=docker&logoColor=white)](https://github.com/Rishabhmannu/financebench-rag-agent/pkgs/container/financebench-rag-agent-api)
[![HuggingFace dataset](https://img.shields.io/badge/HuggingFace-Voyage_embeddings-FFD21E?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/cmpunkmannu/financebench-voyage-finance-2-embeddings)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/Rishabhmannu/financebench-rag-agent/blob/main/LICENSE)

这是一个支持基于角色的访问控制（RBAC）的金融文档问答 RAG 系统。在公开的 FinanceBench 基准上，正确率为 **72.7%**。系统采用按需启用的研究型 Agent 检索、BGE Cross-Encoder 重排器，以及自托管的大模型可观测性组件。

## 评测结果

在 FinanceBench 基准上进行评测，共包含来自 32 家公司的 150 个问题：

| 指标 | 结果 |
|---|---:|
| 正确率 | **72.7%**（109/150） |
| 拒答率 | 6.7%（10/150） |
| RAGAS Faithfulness | 0.747 |
| DeepEval Faithfulness | 0.844 |
| DeepEval Contextual Recall | 0.768 |

按问题类型统计的正确率：lookup 68.6%（n=86）、multi-hop 84.6%（n=13）、calc 76.5%（n=51）。

正确性由 Claude Sonnet 4.6 配合结构化提示词进行判定，并在 89 道人工标注题目上校准；与人工标注的一致性 Cohen's κ 为 0.932，并加入了防止评判过于宽松的检查。完整评测方法、不同评判器的分数和复现命令见[评测文档](docs/evaluation.md)。

## 与已发表 FinanceBench 系统的比较

| 系统 | 方法 | 正确率 |
|---|---|---:|
| [Mafin 2.5 / PageIndex](https://github.com/VectifyAI/Mafin2.5-FinanceBench) | 基于层级文档树的无向量检索推理 | **98.7%** |
| [DANA](https://arxiv.org/abs/2410.02823) | 领域感知的神经符号 Agent，结合确定性算子 | 94.3% |
| GPT-4-Turbo + 长上下文（128k） | 将整篇文档放入提示词 | ~79% |
| Claude-2 + 长上下文（100k） | 将整篇文档放入提示词 | ~76% |
| **本项目** | 选择性研究 Agent 子图 + RBAC + HITL 的多 Agent RAG | **72.7%** |
| [FinanceBench 论文基线](https://arxiv.org/abs/2311.11944) | 向量检索 + GPT-4 / Llama-2 | 38–43% |
| GPT-4-Turbo + Top-K 向量 RAG | 不含 Agent 的标准检索 | ~19% |

长上下文方案的分数更高，但在企业场景中不容易部署：10-K 年报经常超过 128k token，整篇文档放入提示词在规模化场景下会带来较高延迟和成本。本项目的 72.7% 来自一条按生产场景设计的链路：固定机构文档库、批量检索、在存储检索层实施 RBAC，并对高风险输出设置 HITL 审批。**项目目前仍是本地运行的项目，并未部署到生产环境。**

## 功能演示

### 基于角色的访问控制

分析师无权访问机密发票；切换为 C-level 用户重新登录后，即可查询同一内容。权限在检索层执行。

![RBAC 角色切换演示](https://raw.githubusercontent.com/Rishabhmannu/financebench-rag-agent/main/docs/demos/rbac.gif)

### 人工审批（HITL）

金额超过 10 万美元的财务回答会进入审批流程；管理员可在另一个终端批准，随后将答案返回给用户。审批支持不同用户、跨会话完成。

![HITL 多方审批演示](https://raw.githubusercontent.com/Rishabhmannu/financebench-rag-agent/main/docs/demos/hitl.gif)

### 对话记忆

系统会结合当前会话历史理解追问，例如根据上一轮对话把“And Microsoft?”改写成完整问题。

![对话记忆演示](https://raw.githubusercontent.com/Rishabhmannu/financebench-rag-agent/main/docs/demos/memory.gif)

## 快速体验

```bash
pip install financebench-rag-agent
financebench setup                    # 启动包含 4 个服务的 Docker 环境，并导入 8 份示例 PDF
financebench login -u analyst         # 密码：analyst123
financebench chat
```

完整的 FinanceBench 360 份 PDF 文档集以预向量化快照的形式发布在 [Hugging Face Hub](https://huggingface.co/datasets/cmpunkmannu/financebench-voyage-finance-2-embeddings)，包含 voyage-finance-2 向量、切片文本和清单。使用它可以在几分钟内导入完整基准数据集，并省去约 5–15 美元的嵌入费用和约 30 分钟的文档处理时间：

```bash
financebench seed --from-hf cmpunkmannu/financebench-voyage-finance-2-embeddings
```

## 系统架构

![系统架构：包含 RBAC 权限门、分层安全检查、简单问题与研究型 Agent 路由、幻觉检查和 HITL 审批的 18 节点 LangGraph 流程；后端使用 Qdrant、PostgreSQL 和 Redis](https://raw.githubusercontent.com/Rishabhmannu/financebench-rag-agent/main/docs/diagrams/architecture.png)

路由器将问题分为简单查询和需要研究的问题。简单查询走快速路径：检索 → BGE 重排 → 相关性评分 → Claude 生成答案。研究型问题进入多轮子流程：拆分问题、逐个检索、评估证据是否充分，最后综合答案。RBAC 在 Qdrant 的 payload 过滤层执行，因此研究型查询也不能绕过权限控制。高风险答案（超过对应角色的金额阈值）会通过 LangGraph 的 `interrupt()` 暂停并等待多人审批；流程状态保存在 PostgreSQL 检查点中，因此容器重启后仍可继续处理。

## 技术栈

- **后端：** FastAPI、LangGraph、Qdrant、PostgreSQL、Redis、PyJWT
- **客户端：** `financebench` CLI，使用 typer、rich、prompt_toolkit、httpx-sse，通过 SSE 流式传输 token
- **大模型：** Claude Sonnet 4.6、gpt-4o-mini、Llama 3.3（可选，通过 Groq 调用）
- **检索：** OpenAI text-embedding-3-small 或 voyage-finance-2；BGE-reranker-v2-m3 Cross-Encoder
- **可观测性：** 自托管 LiteLLM Proxy、Langfuse v3、Redis 语义缓存（仅完整服务栈）
- **安全：** Microsoft Presidio PII 检测、LLM Guard、LLM 分类器（三层检查）
- **评测：** RAGAS、DeepEval、自定义 LLM 正确性评判器

## 已知限制

- **尚未部署到生产环境：** 当前通过 `docker compose up -d` 在本地运行，没有公开服务地址或真实线上流量。
- **目前以 CLI 作为主要客户端：** Next.js Web 前端正在开发中（`web/`），尚未接入部署流程。
- **评测结果低于已发表的领先系统：** 例如 Mafin 2.5 为 98.7%、DANA 为 94.3%，详情见上方比较表。

## 从源码运行

```bash
git clone https://github.com/Rishabhmannu/financebench-rag-agent.git
cd financebench-rag-agent
pip install -e ".[backend,dev]" && cp .env.example .env   # 安装后端和开发依赖
financebench setup                                         # 启动 Docker Compose 并导入语料
```

完整的 11 服务自托管方案（LiteLLM + Langfuse）、升级流程和部署加固说明，见[部署文档](docs/deploy.md)和[升级文档](docs/upgrade.md)。

## 更多文档

- [CLI 使用说明](docs/cli.md)：命令参考、斜杠命令和多人 HITL 流程
- [部署文档](docs/deploy.md)：服务栈配置、环境变量、备份和安全加固
- [升级指南](docs/upgrade.md)：按变更类型整理的升级说明
- [评测文档](docs/evaluation.md)：评测方法、结果和复现步骤
- [工程日志](docs/engineering-log.md)：工程决策与取舍
- [本地配置](docs/setup.md)：测试账号、环境和开发命令
- [架构说明](docs/architecture.md) · [API 参考](docs/api-reference.md) · [RBAC 权限矩阵](docs/rbac-matrix.md) · [Web 前端说明](web/README.md)

## 许可证

MIT
