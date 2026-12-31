"""Authenticated, read-only RBAC filter demonstration."""

import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from qdrant_client.models import FieldCondition, Filter, MatchValue
from starlette.concurrency import run_in_threadpool

from src.api.dependencies import get_current_user
from src.config.rbac_config import get_permissions
from src.config.settings import settings
from src.models.auth import User
from src.services.vector_store import build_retrieval_filter, get_qdrant_client

router = APIRouter(prefix="/rbac", tags=["rbac"])
logger = logging.getLogger(__name__)


def _count_accessible(doc_type: str, permissions: dict) -> int:
    # 与正常 RAG 检索使用同一套角色和密级过滤，再增加指定类型。
    base = build_retrieval_filter(
        allowed_doc_types=permissions["allowed_doc_types"],
        allowed_confidentiality=permissions["allowed_confidentiality"],
    )
    conditions = list(base.must or []) if base else []
    conditions.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
    client = get_qdrant_client()
    try:
        result = client.count(
            collection_name=settings.QDRANT_COLLECTION,
            count_filter=Filter(must=conditions),
            exact=True,
        )
        return result.count
    finally:
        client.close()


@router.get("/probe")
async def probe(doc_type: Literal["10k", "10q", "8k"], user: User = Depends(get_current_user)):
    """Count matching chunks visible to the authenticated role, not documents."""
    try:
        permissions = get_permissions(user.role)
        allowed_types = permissions["allowed_doc_types"]
        allowed = "*" in allowed_types or doc_type in allowed_types
        count = await run_in_threadpool(_count_accessible, doc_type, permissions)
    except Exception:
        logger.exception("RBAC probe unavailable")
        raise HTTPException(status_code=503, detail="Permission probe unavailable")
    return {"doc_type": doc_type, "role": user.role, "allowed": allowed, "accessible_chunk_count": count}
