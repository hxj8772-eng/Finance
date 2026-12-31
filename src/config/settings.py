from pydantic import model_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # --- 环境配置 ---
    ENVIRONMENT: str = "dev"
    LOG_LEVEL: str = "INFO"

    # --- CORS 跨域配置 ---
    CORS_ORIGINS: list[str] = ["*"]

    # --- LLM 服务提供方 ---
    OPENAI_API_KEY: str = ""
    DEEPSEEK_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    FIREWORKS_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    VOYAGE_API_KEY: str = ""
    ABACI_NLP_API_KEY: str = ""

    # --- 外部评测服务 ---
    # Patronus AI 托管的模糊匹配评判器，用于与 FinanceBench 外部结果进行比较。
    # 免费套餐每月可评估 150 个样本，足够运行一次 FinanceBench。
    PATRONUS_API_KEY: str = ""
    # 覆盖选项：强制所有 LLM 调用都使用 OpenAI（评测时可绕过 Groq 免费套餐的速率限制）。
    # 默认 False，即生产配置采用 Groq + OpenAI + Anthropic 混合路由。
    FORCE_OPENAI_ONLY: bool = False
    # 本地学习时可将全部主图模型调用切换至 DeepSeek；Embedding 保持独立配置。
    FORCE_DEEPSEEK_ONLY: bool = False
    DEEPSEEK_MODEL: str = "deepseek-flash"
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"
    # 高调用量的“快速路径”节点（router、grader、query rewriter）使用 Groq。
    # 即使已设置 GROQ_API_KEY，也可将此项设为 False，改用 OpenAI——FinanceBench 评测可能产生
    # 1200 次以上 grader 调用，轻易超过免费套餐每日 100k token 的上限。默认 True，以保持生产延迟特征。
    USE_GROQ_FAST_PATH: bool = True

    # --- LangSmith 配置 ---
    LANGCHAIN_TRACING_V2: bool = True
    LANGCHAIN_PROJECT: str = "rag-agent-dev"
    LANGCHAIN_API_KEY: str = ""

    # --- 身份认证 ---
    JWT_SECRET: str = "dev-secret-change-in-production"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRY_HOURS: int = 24

    # --- Qdrant 配置 ---
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION: str = "financial_docs"

    # --- 文档（Sprint 9 前端 PDF 引文跳转）---
    # `GET /documents/{filename}` 从该文件系统根目录提供 PDF 文件。
    # 文件名会进行路径穿越校验；只允许访问此目录中的同名文件，不会递归查找子目录。
    DOCUMENTS_ROOT: str = "data/sample"

    # --- LiteLLM 网关（Sprint 8 8a）---
    # 统一代理所有 LLM 调用。设置后，src/services/llm_factory.py 会将 Anthropic、OpenAI、Groq
    # 请求转发到此 URL，而不是直接访问服务商 API。默认留空，继续使用直连模式（与 Sprint 7.x 一致）。
    # Docker Compose 网络内可设为 `http://litellm:4000`；在宿主机开发时可设为 `http://localhost:4000`。
    LITELLM_URL: str = ""

    # --- Langfuse（Sprint 8 8c + 8d）---
    # 自托管的 Langfuse 实例。LiteLLM 通过成功/失败回调将每条 LLM trace 转发给它；
    # `/admin/costs` endpoint 会查询公开 API，按用户、模型和时间范围汇总费用。
    # 默认值与 docker-compose.yml 自动初始化的项目密钥一致，因此本地首次启动无需额外配置。
    LANGFUSE_HOST: str = "http://langfuse-web:3000"
    LANGFUSE_PUBLIC_KEY: str = "pk-lf-aa6baaad5f2b2115993cb1932d831e09"
    LANGFUSE_SECRET_KEY: str = "sk-lf-demo-only"

    # --- PostgreSQL 配置 ---
    POSTGRES_DB: str = "rag_agent"
    POSTGRES_USER: str = "rag_user"
    POSTGRES_PASSWORD: str = "devpassword"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432

    @property
    def postgres_url(self) -> str:
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    # --- Agent 阈值 ---
    HALLUCINATION_THRESHOLD: float = 0.7
    GRADING_MIN_RELEVANT_CHUNKS: int = 1
    MAX_RETRIEVAL_RETRIES: int = 2
    MAX_GENERATION_RETRIES: int = 2
    HITL_AMOUNT_THRESHOLD: int = 100_000
    # 检索：通过 dense + BM25 混合检索并使用 RRF 融合，尽量扩大候选范围，为 reranker 提供足够选择。
    RETRIEVAL_TOP_K: int = 50
    # Reranker：由 Cross-Encoder 缩小候选范围，筛出最终交给 grader 和 generator 的片段。
    RERANKER_TOP_K: int = 8
    # reranker 之后的非 LLM 校验
    ENABLE_DETERMINISTIC_VALIDATOR: bool = True
    VALIDATOR_MIN_KEEP: int = 3
    # Grader 空上下文 fallback（Sprint 7.7 Day 7）：若 grader 未选出任何相关片段，则尽力放行
    # reranker 的 Top-K 片段，而不是直接拒答。实验性功能——Day 7 的 FinanceBench 开发集测试未挽救任何题
    #（0 题提升、1 题退化），因为被拒绝的片段确实不相关。默认关闭；若某部署的下游更能容忍低置信度片段，可单独启用。
    ENABLE_GRADER_EMPTY_CONTEXT_FALLBACK: bool = False
    # 研究 Agent 综合步骤中的 Calculator 工具（Sprint 7.8 Day 18 实验）。
    # Day 19 全量评测中，基准正确率下降 4 个百分点（44.7% → 40.7%）：
    # 综合结果中的 "Verified arithmetic = X" 触发了 6 次额外的 hallucination-checker 免责声明，
    # 正好对应净下降的 6 题。计算类题目本身的分数没有变化。代码保留在此开关之后供后续迭代；
    # 默认 False，以保持 Sprint 7.8 的标准 voyage 路径。
    ENABLE_CALCULATOR_TOOL: bool = False
    # 学习式 LTR 门控（Phase 2）
    ENABLE_LTR_GATE: bool = False
    LTR_GATE_MODEL_PATH: str = "data/models/ltr_gate.json"
    LTR_GATE_HIGH_CONFIDENCE: float = 0.9
    LTR_GATE_LOW_CONFIDENCE: float = 0.1
    # 可选的选择性检索评估器（Phase 4）
    ENABLE_SELECTIVE_RETRIEVAL_EVALUATOR: bool = False
    RETRIEVAL_EVALUATOR_MIN_CONFIDENCE: float = 0.55

    # --- Multi-HyDE 配置（Sprint 7.10a）---
    # 为每个问题生成 N 个假设答案并分别向量化；对原始 query 和 N 个假设答案执行 hybrid_search，
    # 再用 RRF 融合结果、去重并返回 Top-K。该方法针对“问题措辞”和“10-K 文档措辞”之间的词汇差异：
    # 假设答案采用更接近文档的表达，从而更容易召回目标段落。参考：arXiv 2509.16369
    #（金融问答准确率提升 11.2%，幻觉减少 15%）。
    ENABLE_MULTI_HYDE: bool = False
    MULTI_HYDE_N: int = 3
    MULTI_HYDE_MODEL: str = "gpt-4o-mini"
    # Temperature > 0：这里需要 N 个彼此不同的假设答案。
    MULTI_HYDE_TEMPERATURE: float = 0.3

    # --- Embedding 配置 ---
    # 服务商路由："openai"（默认）或 "voyage"。选择 "voyage" 时使用 voyage-finance-2
    #（Sprint 7.8 第 1 周）；同时将 EMBEDDING_MODEL 设为 "voyage-finance-2"，
    # 并将 EMBEDDING_DIMENSIONS 设为 1024。
    EMBEDDING_PROVIDER: str = "openai"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSIONS: int = 1536

    # --- LLM 模型 ---
    # 对延迟敏感的分类和路由任务继续使用 Groq。
    ROUTER_MODEL: str = "llama-3.3-70b-versatile"
    GRADER_MODEL: str = "llama-3.3-70b-versatile"
    # Sprint 7b 将 generator 和 hallucination checker 升级为 Claude Sonnet 4.6，以提升指令遵循和依据核验能力。
    # OpenAI 仍作为 fallback。
    GENERATOR_MODEL: str = "claude-sonnet-4-6"
    # --- Sprint 7.9 Day 3 发布：按任务分层选择模型 ---
    # 依据：Day 2 在开发集（每组 n=30）上测试了 4 种从 Sonnet 4.6 降级到更便宜模型的方案。
    # Day 2.5 的基线噪声测量发现，即使设置完全相同，开发集也会净波动 3 题
    #（4 道 lookup 题噪声较大：00735、00685、03029、00215）。其中 3 种降级方案与噪声范围相当，
    # 可安全替换；第 4 种（将 synthesize 改为 Haiku 4.5）低于噪声线 1 题，属于真实退化，
    # 因此 synthesize 继续使用 Sonnet 4.6。
    HALLUCINATION_MODEL: str = "claude-sonnet-4-6"  # component-F1 ablation (75-Q κ=0.932 labels): macro-F1 0.659 → 0.730 (+0.071), hallu-class F1 0.500 → 0.622
    # HITL 高风险回答：根据 Vectara 幻觉排行榜，不再使用 Opus 4.7
    #（在核验任务中，Sonnet 4.6 的幻觉率低于 Opus 4.6）。此外也避开了 Opus 4.7 的
    # `temperature` 弃用问题。完整引用链见 SESSION_HANDOFF.md §8d。
    HIGH_STAKES_HALLUCINATION_MODEL: str = "claude-sonnet-4-6"  # ↓ from opus-4-7 (saves ~$0.30/eval avg)
    # --- 研究 Agent 子任务模型（Sprint 7.9 Workstream A）---
    # decompose 和 sufficiency 属于结构化输出分类任务；gpt-4o-mini 的成本低约 20 倍。
    # synthesize 继续使用 Sonnet 4.6，因为 Haiku 4.5 在开发集上出现了真实退化
    #（比噪声线多下降 1 题）。
    RESEARCH_AGENT_DECOMPOSE_MODEL: str = "gpt-4o-mini"        # ↓ from sonnet-4-6 (saves ~$0.55/eval)
    RESEARCH_AGENT_SUFFICIENCY_MODEL: str = "gpt-4o-mini"      # ↓ from sonnet-4-6 (saves ~$0.55/eval)
    RESEARCH_AGENT_SYNTHESIZE_MODEL: str = "claude-sonnet-4-6"  # KEPT (Haiku regression)
    # 旧版 OpenAI fallback 模型：Anthropic 调用失败或启用 FORCE_OPENAI_ONLY 时使用。
    OPENAI_FALLBACK_MODEL: str = "gpt-4o-mini"

    # Sprint 7.17 后续改动：可选择通过兼容 OpenAI API 的服务商，将 grader 路由到 Llama-3.3-70B-Instruct。
    # 默认关闭；在全量评测确认 grader 基准上 gold recall 提升 16 个百分点能转化为 FinanceBench 总分提升前，
    # 生产配置继续使用 gpt-4o-mini。
    #
    # 设置 USE_LLAMA_GRADER 可启用此功能；LLAMA_GRADER_PROVIDER 选择服务商：
    #   - "openrouter"（默认，付费约 $0.04/百万 token，不受免费套餐突发速率限制影响）
    #   - "fireworks"（免费套餐速率不稳定，全量评测可能因 429 而丢失片段）
    USE_LLAMA_GRADER: bool = False
    LLAMA_GRADER_PROVIDER: str = "openrouter"  # "openrouter" | "fireworks"
    LLAMA_GRADER_MODEL_OPENROUTER: str = "meta-llama/llama-3.3-70b-instruct"
    LLAMA_GRADER_MODEL_FIREWORKS: str = "accounts/fireworks/models/llama-v3p3-70b-instruct"

    @property
    def langchain_project_name(self) -> str:
        """Return env-specific LangSmith project name."""
        if self.LANGCHAIN_PROJECT != "rag-agent-dev":
            return self.LANGCHAIN_PROJECT
        env_suffix = {"dev": "dev", "staging": "staging", "production": "prod"}
        return f"rag-agent-{env_suffix.get(self.ENVIRONMENT, self.ENVIRONMENT)}"

    @model_validator(mode="after")
    def validate_production_settings(self):
        """Enforce safety checks for production environment."""
        if self.ENVIRONMENT == "production":
            if self.JWT_SECRET == "dev-secret-change-in-production":
                raise ValueError("JWT_SECRET must be changed from default in production!")
            if self.POSTGRES_PASSWORD == "devpassword":
                raise ValueError("POSTGRES_PASSWORD must be changed from default in production!")
            if "*" in self.CORS_ORIGINS:
                raise ValueError("CORS_ORIGINS must not be wildcard '*' in production!")
        return self

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
