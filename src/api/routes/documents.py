"""RBAC-checked PDF document serving for the frontend citation clickthrough.

Frontend renders source chips on each answer (`{source_file, page}`); clicking
a chip opens the PDF in an in-browser viewer. That viewer needs to fetch the
PDF over HTTP — which means we expose the file but must NOT bypass RBAC.

Design:
  1. Resolve the requested filename to a Qdrant chunk and read its
     `doc_type` + `confidentiality` payload.
  2. Compare against the caller's role permissions; reject if not allowed.
  3. Validate the filename against path traversal (no ``../``, no absolute
     paths, no resolving outside DOCUMENTS_ROOT).
  4. Stream the file with `Content-Disposition: inline` so browsers render
     in-window rather than triggering a download.

If a filename has been ingested but its underlying file is missing on disk
we surface a 404 — Qdrant being the source of truth for "what's indexed"
means RBAC still applies even when the file is gone, but we don't fabricate
a fake response.
"""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from qdrant_client.models import FieldCondition, Filter, MatchValue

from src.api.dependencies import get_current_user
from src.config.rbac_config import get_permissions
from src.config.settings import settings
from src.models.auth import User
from src.services.vector_store import get_qdrant_client

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


def _lookup_document_meta(filename: str) -> dict | None:
    """Fetch a single chunk for this filename to read doc_type + confidentiality.

    Qdrant `scroll` with a filter is the cheapest way — we only need one
    chunk to read the doc-level metadata (all chunks of one document share
    the same `doc_type` and `confidentiality`).
    """
    client = get_qdrant_client()
    try:
        points, _ = client.scroll(
            collection_name=settings.QDRANT_COLLECTION,
            scroll_filter=Filter(
                must=[FieldCondition(key="source_file", match=MatchValue(value=filename))]
            ),
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
    except Exception as e:
        logger.warning("Qdrant scroll for %s failed: %s", filename, e)
        return None
    if not points:
        return None
    payload = points[0].payload or {}
    return {
        "doc_type": payload.get("doc_type"),
        "confidentiality": payload.get("confidentiality"),
    }


def _is_allowed(perms: dict, meta: dict) -> bool:
    """Apply the standard RBAC check: doc_type + confidentiality must be in
    the caller's allowed sets. Admin's `["*"]` wildcard short-circuits.
    """
    doc_type = meta.get("doc_type")
    conf = meta.get("confidentiality")
    allowed_types = perms.get("allowed_doc_types") or []
    allowed_conf = perms.get("allowed_confidentiality") or []
    type_ok = "*" in allowed_types or doc_type in allowed_types
    conf_ok = "*" in allowed_conf or conf in allowed_conf
    return type_ok and conf_ok


@router.get("/{filename}")
async def get_document(filename: str, user: User = Depends(get_current_user)):
    # 路径穿越防护：文件名必须是 DOCUMENTS_ROOT 目录下的纯 basename。
    # 在访问文件系统前，拒绝包含路径分隔符、父目录引用或非 PDF 扩展名的输入。
    if "/" in filename or "\\" in filename or ".." in filename or filename.startswith("."):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename")
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Only PDF files are served")

    root = Path(settings.DOCUMENTS_ROOT).resolve()
    target = (root / filename).resolve()
    # 深度防御：即使文件名通过了 basename 检查，也要确认解析后的路径仍位于 DOCUMENTS_ROOT 内。
    if not str(target).startswith(str(root) + "/") and target != root:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename")

    # RBAC：从 Qdrant 读取文档元数据，并与调用者的角色权限进行比较。
    # 在检查文件是否存在之前先执行权限检查，避免通过 404 和 403 的差异向未授权用户泄露
    # “这个文件名已被索引”的信息。
    meta = _lookup_document_meta(filename)
    if meta is None:
        # 文件不在索引中，说明它不是已知文档，按未找到处理。
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    perms = get_permissions(user.role)
    if not _is_allowed(perms, meta):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access to this document is not permitted for your role")

    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document file not on disk")

    return FileResponse(
        path=str(target),
        media_type="application/pdf",
        filename=filename,
        # 使用 `inline`，让 PDF viewer 嵌入页面显示，而不是作为附件下载。
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )
