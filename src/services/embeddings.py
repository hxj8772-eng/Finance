"""Dense embedding 服务：根据配置调用对应的 provider。

provider 由 `settings.EMBEDDING_PROVIDER` 决定：openai 使用 text-embedding-3 系列；
voyage 使用 voyage-finance-2，并区分 query/document 类型；abaci 使用兼容 OpenAI API
的 Fin-E5 服务，query 会增加 Instruct 前缀，文档文本保持原样。
`embed_text` 用于检索时生成单条 query 向量，`embed_texts` 用于批量索引语料。
Voyage SDK 不会自动重试临时错误，因此代码对限流、5xx、超时和网络错误使用指数退避；
AbaciNLP 使用的 OpenAI SDK 自带重试。
"""
from __future__ import annotations

import logging
import time

from openai import OpenAI

from src.config.settings import settings

logger = logging.getLogger(__name__)

_openai_client: OpenAI | None = None
_voyage_client = None  # voyageai.Client, lazy-imported
_abaci_client: OpenAI | None = None

VOYAGE_MAX_RETRIES = 5
VOYAGE_INITIAL_BACKOFF_S = 2.0

ABACI_BASE_URL = "https://abacinlp.com/v1"
ABACI_QUERY_INSTRUCTION = (
    "Given a financial question, retrieve relevant passages that answer the query."
)


def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
    return _openai_client


def _get_voyage_client():
    global _voyage_client
    if _voyage_client is None:
        import voyageai

        _voyage_client = voyageai.Client(api_key=settings.VOYAGE_API_KEY)
    return _voyage_client


def _get_abaci_client() -> OpenAI:
    global _abaci_client
    if _abaci_client is None:
        _abaci_client = OpenAI(
            api_key=settings.ABACI_NLP_API_KEY,
            base_url=ABACI_BASE_URL,
        )
    return _abaci_client


def _abaci_format_query(text: str) -> str:
    """按 AbaciNLP 检索约定，为 query 添加 Instruct 前缀，文档不添加。"""
    return f"Instruct: {ABACI_QUERY_INSTRUCTION}\nQuery: {text}"


def _abaci_embed(texts: list[str], input_type: str) -> list[list[float]]:
    """通过兼容 OpenAI API 的客户端调用 AbaciNLP。

    input_type="query" 时为每条文本添加 Instruct 前缀；
    input_type="document" 时直接传入原文。
    """
    if input_type == "query":
        formatted = [_abaci_format_query(t) for t in texts]
    else:
        formatted = texts
    response = _get_abaci_client().embeddings.create(
        input=formatted, model=settings.EMBEDDING_MODEL
    )
    return [item.embedding for item in response.data]


def _voyage_embed(texts: list[str], input_type: str) -> list[list[float]]:
    """调用 Voyage embedding；遇到临时错误时执行指数退避重试。

    可重试错误：限流（429）、5xx、超时、连接中断。
    不可重试错误（直接抛出）：认证失败（401）、请求无效（400）。
    """
    import voyageai.error as ve

    backoff = VOYAGE_INITIAL_BACKOFF_S
    last_err: Exception | None = None
    for attempt in range(1, VOYAGE_MAX_RETRIES + 1):
        try:
            response = _get_voyage_client().embed(
                texts=texts,
                model=settings.EMBEDDING_MODEL,
                input_type=input_type,
            )
            return response.embeddings
        except (
            ve.RateLimitError,
            ve.ServerError,
            ve.ServiceUnavailableError,
            ve.Timeout,
            ve.TryAgain,
            ve.APIConnectionError,
        ) as err:
            last_err = err
            if attempt == VOYAGE_MAX_RETRIES:
                break
            logger.warning(
                "Voyage transient error (attempt %d/%d): %s — retrying in %.1fs",
                attempt, VOYAGE_MAX_RETRIES, type(err).__name__, backoff,
            )
            time.sleep(backoff)
            backoff *= 2
    raise RuntimeError(
        f"Voyage embed failed after {VOYAGE_MAX_RETRIES} attempts: {last_err}"
    )


def embed_text(text: str, input_type: str = "query") -> list[float]:
    """将单条文本转换为浮点向量。

    query 向量按 provider、model、input_type 和文本内容缓存；文档向量在入库时
    只计算一次并存入 Qdrant，不进入此缓存。
    """
    if input_type == "query":
        from src.services.result_cache import get_or_compute

        return get_or_compute(
            "query-emb",
            (
                settings.EMBEDDING_PROVIDER,
                settings.EMBEDDING_MODEL,
                input_type,
                text,
            ),
            lambda: _embed_one_uncached(text, input_type),
        )
    return _embed_one_uncached(text, input_type)


def _embed_one_uncached(text: str, input_type: str) -> list[float]:
    if settings.EMBEDDING_PROVIDER == "voyage":
        return _voyage_embed([text], input_type=input_type)[0]
    if settings.EMBEDDING_PROVIDER == "abaci":
        return _abaci_embed([text], input_type=input_type)[0]
    response = _get_openai_client().embeddings.create(
        input=text, model=settings.EMBEDDING_MODEL
    )
    return response.data[0].embedding


def embed_texts(texts: list[str], input_type: str = "document") -> list[list[float]]:
    """通过一次 API 调用批量生成多条文本向量。"""
    if settings.EMBEDDING_PROVIDER == "voyage":
        return _voyage_embed(texts, input_type=input_type)
    if settings.EMBEDDING_PROVIDER == "abaci":
        return _abaci_embed(texts, input_type=input_type)
    response = _get_openai_client().embeddings.create(
        input=texts, model=settings.EMBEDDING_MODEL
    )
    return [item.embedding for item in response.data]
