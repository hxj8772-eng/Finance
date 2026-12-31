import logging

from src.config.rbac_config import get_permissions
from src.models.state import RAGState

logger = logging.getLogger(__name__)


def rbac_gate(state: RAGState) -> dict:
    """校验用户角色，并设置允许访问的文档类型。"""
    role = state.get("user_role", "analyst")
    permissions = get_permissions(role)

    logger.info(f"RBAC gate: role={role}, allowed_doc_types={permissions['allowed_doc_types']}")

    return {
        "allowed_doc_types": permissions["allowed_doc_types"],
    }
