from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
async def health_check():
    return {"status": "ok"}


@router.get("/warm")
async def warm():
    """Deep pre-warm: load AND EXERCISE every cold-start-prone component.

    0.1.0 → 0.1.1: extended warm to also load dense embedding client + LLM
    factories. 0.1.1 → 0.1.2: actually run a dummy inference through each
    component. The 0.1.1 warm INSTANTIATED LangChain LLM client objects but
    didn't make HTTP calls. The first real query still paid the TLS-handshake
    + connection-pool init cost. On the M1 test, this manifested as ~3 min
    of invisible time in guardrails (LLM Guard transformer load) + slow first
    LLM RPCs.

    Cost: ~$0.005 per warm (4-5 tiny LLM calls + 1 OpenAI embed). One-time
    per uvicorn process — eats the cold-start tax before the user sees it.
    Total wall time: 10-30s on M1, ~5-10s on M4.
    """
    import time
    timings_ms: dict[str, int] = {}
    loaded: dict[str, str] = {}

    def _timed(name: str, fn):
        """Run fn(), record elapsed ms or capture error string into loaded."""
        t0 = time.monotonic()
        try:
            result = fn()
            timings_ms[name] = int((time.monotonic() - t0) * 1000)
            return result
        except Exception as e:
            timings_ms[name] = int((time.monotonic() - t0) * 1000)
            loaded[name] = f"error: {type(e).__name__}: {str(e)[:120]}"
            return None

    # 1. BGE reranker——执行实际的 dummy 前向计算（强制加载权重并完成 JIT）。
    def _warm_reranker():
        from src.services.reranker_service import get_reranker
        rk = get_reranker()
        # 对 dummy（query、chunk）对打分，实际运行 Cross-Encoder。
        rk.predict([("warmup query", "warmup passage")])
        return type(rk).__name__
    res = _timed("reranker", _warm_reranker)
    if res is not None:
        loaded["reranker"] = res

    # 2. Sparse BM25 embedder——加载模型并向量化一个 token（FastEmbed 使用 lazy load）。
    def _warm_sparse():
        from src.services.vector_store import compute_sparse_vectors
        compute_sparse_vectors(["warmup"])
        return "SparseTextEmbedding"
    res = _timed("sparse_embedder", _warm_sparse)
    if res is not None:
        loaded["sparse_embedder"] = res

    # 3. Dense embedder——向 OpenAI/Voyage 发起一次 HTTP 请求，预热 TLS 连接池。
    def _warm_dense():
        from src.services.embeddings import embed_text
        v = embed_text("warmup", input_type="query")
        return f"dim={len(v)}"
    res = _timed("dense_embedder", _warm_dense)
    if res is not None:
        loaded["dense_embedder"] = res

    # 4. Guardrails LLM Guard——本地 transformer，是冷启动耗时最大的来源。
    # M1 的测量发现，首次 query 在 entity_extractor 前有 3 分钟未记录的耗时，很可能来自模型加载。
    # 在此处提前加载。
    def _warm_guardrails():
        from src.services.guardrails_service import check_injection_llm_guard
        check_injection_llm_guard("warmup query")
        return "LLMGuard"
    res = _timed("guardrails", _warm_guardrails)
    if res is not None:
        loaded["guardrails"] = res

    # 4b. Presidio PII 检测——spaCy en_core_web_lg 会在首次调用时加载。
    # 0.1.5 之前，镜像中没有该模型，每次聊天 query 都会触发 400 MB 的 pip install --user fallback。
    # 0.1.5 已在 Dockerfile 中预装模型，但仍在此处预热，确保未来回归（例如新基础镜像缺少模型）
    # 能显示为向导中的“组件加载失败”，而不是每次 query 都静默浪费约 130 秒。
    def _warm_pii():
        from src.services.guardrails_service import _get_presidio_engines, detect_pii
        detect_pii("warmup")
        analyzer, _ = _get_presidio_engines()
        return "Presidio" if analyzer is not None else "presidio-unavailable"
    res = _timed("pii_detection", _warm_pii)
    if res is not None:
        loaded["pii_detection"] = res

    # 5. Entity-extractor LLM——执行一次极小请求以预热 HTTP 连接池。
    def _warm_entity():
        from langchain_core.messages import HumanMessage
        from src.services.llm_factory import LLMFactory
        llm = LLMFactory.get_router_llm()  # entity_extractor uses same provider
        llm.invoke([HumanMessage(content="ok")])
        return type(llm).__name__
    res = _timed("entity_llm", _warm_entity)
    if res is not None:
        loaded["entity_llm"] = res

    # 6. Grader LLM（根据 USE_GROQ_FAST_PATH，可能使用 Groq 或 OpenAI）。
    def _warm_grader():
        from langchain_core.messages import HumanMessage
        from src.services.llm_factory import LLMFactory
        llm = LLMFactory.get_grader_llm()
        llm.invoke([HumanMessage(content="ok")])
        return type(llm).__name__
    res = _timed("grader_llm", _warm_grader)
    if res is not None:
        loaded["grader_llm"] = res

    # 7. Generator LLM（Claude Sonnet）。使用极短提示词，成本很低。
    def _warm_generator():
        from langchain_core.messages import HumanMessage
        from src.services.llm_factory import LLMFactory
        llm = LLMFactory.get_generator_llm()
        llm.invoke([HumanMessage(content="ok")])
        return type(llm).__name__
    res = _timed("generator_llm", _warm_generator)
    if res is not None:
        loaded["generator_llm"] = res

    total_ms = sum(timings_ms.values())
    return {
        "status": "warm",
        "loaded": loaded,
        "timings_ms": timings_ms,
        "total_ms": total_ms,
    }
