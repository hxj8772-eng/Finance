"""Qdrant 客户端与混合检索实现。

Collection 使用 named vectors：dense vector 负责语义相似度，BM25 sparse vector
负责关键词匹配；查询时通过 Qdrant 的 Reciprocal Rank Fusion（RRF）融合两路结果，
兼顾语义相关和精确词项重合。

混合检索用于弥补问题与 10-K 原文措辞差异，例如问题写 “Apple's revenue”，
文档却使用 “Total net sales”。dense embedding 可能漏掉表面词项差异，BM25 可补足。
"""

import logging
from datetime import datetime, timezone
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchAny,
    PayloadSchemaType,
    PointStruct,
    Prefetch,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from src.config.settings import settings

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
BM25_MODEL_NAME = "Qdrant/bm25"

# 部署计划第 18.3.4 节——embedding 模型指纹。
# 使用保留 UUID 的 sentinel point 保存创建 collection 时的 embedding 配置，以便启动横幅识别
# embedding 模型被悄然切换的情况，避免因向量维度不兼容或潜在空间不同而返回无意义结果。
# 该 UUID 是确定性的，并与 ingestion 使用的随机 UUID 分开（src/ingestion/qdrant_uploader.py:38）。
SENTINEL_POINT_ID = "00000000-0000-0000-0000-000000000001"
META_PAYLOAD_KEY = "_meta"


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)


@lru_cache(maxsize=1)
def get_sparse_embedder():
    """延迟加载 BM25 sparse embedder（fastembed），并缓存实例以避免重复加载开销。"""
    from fastembed import SparseTextEmbedding

    logger.info(f"Loading sparse embedder: {BM25_MODEL_NAME}")
    return SparseTextEmbedding(model_name=BM25_MODEL_NAME)


def compute_sparse_vectors(texts: list[str]) -> list[SparseVector]:
    """为每条输入文本生成对应的 Qdrant SparseVector。"""
    embedder = get_sparse_embedder()
    return [
        SparseVector(indices=list(e.indices), values=list(e.values))
        for e in embedder.embed(texts)
    ]


def ensure_collection(client: QdrantClient, collection_name: str | None = None) -> None:
    """若 collection 不存在，则创建 collection 和 payload 索引。

    Schema 同时包含 named dense vector 和 named sparse vector。此函数不会迁移旧的
    单向量 collection；如需切换 schema，调用方需先删除旧 collection。
    传入 `collection_name` 可指定非默认 collection，例如隔离 FinanceBench 语料。
    """
    target = collection_name or settings.QDRANT_COLLECTION
    collections = [c.name for c in client.get_collections().collections]
    if target in collections:
        return

    client.create_collection(
        collection_name=target,
        vectors_config={
            DENSE_VECTOR_NAME: VectorParams(
                size=settings.EMBEDDING_DIMENSIONS, distance=Distance.COSINE
            ),
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: SparseVectorParams(index=SparseIndexParams(on_disk=False)),
        },
    )
    # 为 RBAC 快速过滤创建 payload 索引。
    for field in ("doc_type", "confidentiality", "company"):
        client.create_payload_index(
            collection_name=target,
            field_name=field,
            field_schema=PayloadSchemaType.KEYWORD,
        )
    # 可选的年份过滤索引；兼容已有 collection。
    try:
        client.create_payload_index(
            collection_name=target,
            field_name="fiscal_year",
            field_schema=PayloadSchemaType.INTEGER,
        )
    except Exception:
        pass

    try:
        upsert_collection_fingerprint(
            client=client,
            collection_name=target,
            embedding_model=settings.EMBEDDING_MODEL,
            embedding_dim=settings.EMBEDDING_DIMENSIONS,
            embedding_provider=settings.EMBEDDING_PROVIDER,
        )
    except Exception as exc:
        logger.warning("Failed to write embedding-model fingerprint to '%s': %s", target, exc)

    logger.info(f"Created hybrid collection '{target}' with dense + sparse vectors")


def upsert_collection_fingerprint(
    client: QdrantClient,
    collection_name: str,
    embedding_model: str,
    embedding_dim: int,
    embedding_provider: str,
) -> None:
    """写入或刷新 sentinel point，记录创建 collection 时使用的 embedding 配置。

    该点使用零 dense vector 和空 sparse vector，检索排名很低，不会进入有效查询的
    top-K。启动信息会读取其配置，用来发现 embedding 配置悄然漂移。
    """
    client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(
                id=SENTINEL_POINT_ID,
                vector={
                    DENSE_VECTOR_NAME: [0.0] * embedding_dim,
                    SPARSE_VECTOR_NAME: SparseVector(indices=[], values=[]),
                },
                payload={
                    META_PAYLOAD_KEY: True,
                    "embedding_model": embedding_model,
                    "embedding_dim": embedding_dim,
                    "embedding_provider": embedding_provider,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            )
        ],
    )


def get_collection_fingerprint(client: QdrantClient, collection_name: str) -> dict | None:
    """读取 sentinel payload；若 collection 创建早于此功能，则返回 None，视为配置未知而非错误。"""
    try:
        result = client.retrieve(
            collection_name=collection_name,
            ids=[SENTINEL_POINT_ID],
            with_payload=True,
            with_vectors=False,
        )
        if not result:
            return None
        return dict(result[0].payload or {})
    except Exception:
        return None


def build_rbac_filter(allowed_doc_types: list[str], allowed_confidentiality: list[str]) -> Filter | None:
    """根据 RBAC 权限构造 Qdrant 过滤条件。"""
    conditions = []

    if "*" not in allowed_doc_types:
        conditions.append(FieldCondition(key="doc_type", match=MatchAny(any=allowed_doc_types)))

    if "*" not in allowed_confidentiality:
        conditions.append(FieldCondition(key="confidentiality", match=MatchAny(any=allowed_confidentiality)))

    return Filter(must=conditions) if conditions else None


def build_retrieval_filter(
    allowed_doc_types: list[str],
    allowed_confidentiality: list[str],
    target_company: str | None = None,
    target_fiscal_year: int | None = None,
) -> Filter | None:
    """构造组合检索过滤条件：RBAC 权限 + 实体条件（Sprint 7a.v2）。

    设置 `target_company`（例如 "apple"）时，会通过 payload 条件排除其他公司的
    chunks，避免 BM25 召回跨实体内容；若未设置（比较类或通用问题），则只应用 RBAC。
    """
    conditions: list = []

    if "*" not in allowed_doc_types:
        conditions.append(FieldCondition(key="doc_type", match=MatchAny(any=allowed_doc_types)))

    if "*" not in allowed_confidentiality:
        conditions.append(FieldCondition(key="confidentiality", match=MatchAny(any=allowed_confidentiality)))

    if target_company:
        conditions.append(FieldCondition(key="company", match=MatchAny(any=[target_company])))
    if target_fiscal_year:
        conditions.append(FieldCondition(key="fiscal_year", match=MatchAny(any=[target_fiscal_year])))

    return Filter(must=conditions) if conditions else None


def hybrid_search(
    client: QdrantClient,
    query_text: str,
    query_dense_vector: list[float],
    rbac_filter: Filter | None = None,
    top_k: int = 50,
    fusion_candidates_per_arm: int = 50,
) -> list[dict]:
    """执行 dense + sparse 混合检索，并通过 RRF 融合结果。

    调用方传入已计算的 dense embedding；这里本地计算 sparse vector，不产生外部 API 成本。

    返回 `top_k` 个候选；主流程通常先召回约 50 个，再由下游 reranker 缩小到最终结果。
    """
    sparse = compute_sparse_vectors([query_text])[0]

    results = client.query_points(
        collection_name=settings.QDRANT_COLLECTION,
        prefetch=[
            Prefetch(
                query=query_dense_vector,
                using=DENSE_VECTOR_NAME,
                limit=fusion_candidates_per_arm,
                filter=rbac_filter,
            ),
            Prefetch(
                query=sparse,
                using=SPARSE_VECTOR_NAME,
                limit=fusion_candidates_per_arm,
                filter=rbac_filter,
            ),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        query_filter=rbac_filter,
        limit=top_k,
        with_payload=True,
    )
    return [
        {
            "content": point.payload.get("content", ""),
            "metadata": {k: v for k, v in point.payload.items() if k != "content"},
            "score": point.score,
        }
        for point in results.points
    ]


# 旧版仅 dense 检索：保留给需要纯语义检索的调用方（例如调试、benchmark）。
# 主流程使用 hybrid_search。
def search(
    client: QdrantClient,
    query_vector: list[float],
    rbac_filter: Filter | None = None,
    top_k: int = 8,
) -> list[dict]:
    """仅执行 dense 语义检索；生产检索优先使用 hybrid_search。"""
    results = client.query_points(
        collection_name=settings.QDRANT_COLLECTION,
        query=query_vector,
        using=DENSE_VECTOR_NAME,
        query_filter=rbac_filter,
        limit=top_k,
        with_payload=True,
    )
    return [
        {
            "content": point.payload.get("content", ""),
            "metadata": {k: v for k, v in point.payload.items() if k != "content"},
            "score": point.score,
        }
        for point in results.points
    ]
