ROLE_PERMISSIONS: dict[str, dict] = {
    "analyst": {
        "allowed_doc_types": ["10k"],
        "allowed_confidentiality": ["public"],
        "max_results": 5,
        "requires_hitl_above": None,
    },
    "finance": {
        "allowed_doc_types": ["10k", "invoice", "expense_policy"],
        "allowed_confidentiality": ["public", "internal"],
        "max_results": 10,
        "requires_hitl_above": 100_000,
    },
    "hr": {
        "allowed_doc_types": ["expense_policy"],
        "allowed_confidentiality": ["public", "internal"],
        "max_results": 5,
        "requires_hitl_above": None,
    },
    "c_level": {
        "allowed_doc_types": ["10k", "invoice", "expense_policy", "board_report"],
        "allowed_confidentiality": ["public", "internal", "confidential"],
        "max_results": 15,
        "requires_hitl_above": 1_000_000,
    },
    "admin": {
        "allowed_doc_types": ["*"],
        "allowed_confidentiality": ["*"],
        "max_results": 20,
        "requires_hitl_above": None,
    },
}


def get_permissions(role: str) -> dict:
    """Return the RBAC permissions for a role.

    Sprint 9.0: delegates to ``src.services.roles_service.get_permissions``,
    which is DB-first with a fallback to the static ``ROLE_PERMISSIONS``
    dict above. Deferred import avoids a circular-dependency cycle
    (roles_service reads ROLE_PERMISSIONS for its fallback).

    Every existing call site keeps working unchanged — graph nodes
    (rbac_gate, retrieval, hitl_gate, hallucination) automatically pick
    up edits made through ``/admin/roles`` without code changes.
    """
    from src.services.roles_service import get_permissions as _db_first
    return _db_first(role)


# Phase 3.5：多人 HITL 审批层级。该规则写在源代码中（不像 ROLE_PERMISSIONS 那样由数据库驱动），
# 因为组织级审批策略不应作为每个租户都能通过 /admin/roles 修改的配置项。
# 如果在动态角色表中添加 can_approve_for 字段，租户可能误将 C-level 问题的审批权授予分析师。
#
# 解释：CAN_APPROVE_FOR[approver_role] 表示该审批角色可以批准哪些角色触发 HITL 暂停的问题。
# "*" 表示匹配所有角色；空集合表示该角色没有审批权限。
#
# admin 自己不会触发 HITL 门控（requires_hitl_above=None），但可以审批任何人的请求。
# clevel 可以审批 finance、hr、analyst 的请求，但不能审批自己的请求
#（因此 clevel 提出超过 $1M 的问题时，仍需 admin 审批）。
CAN_APPROVE_FOR: dict[str, set[str]] = {
    "analyst": set(),
    "finance": set(),
    "hr": set(),
    "c_level": {"finance", "hr", "analyst"},
    "admin": {"*"},
}


def can_approve(approver_role: str, requester_role: str) -> bool:
    """True iff `approver_role` is authorized to approve a HITL-paused query
    submitted by `requester_role`. Self-approval is never allowed."""
    if approver_role == requester_role:
        return False
    allowed = CAN_APPROVE_FOR.get(approver_role, set())
    return "*" in allowed or requester_role in allowed


def approvers_for(requester_role: str) -> list[str]:
    """List of role names authorized to approve `requester_role`'s queries."""
    return sorted(
        role for role, allowed in CAN_APPROVE_FOR.items()
        if role != requester_role and ("*" in allowed or requester_role in allowed)
    )
