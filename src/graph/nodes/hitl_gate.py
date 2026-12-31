import logging
import re

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from src.config.rbac_config import get_permissions
from src.models.state import RAGState

logger = logging.getLogger(__name__)

# 用于从文本中查找美元金额的 Regex。
AMOUNT_PATTERN = re.compile(
    r"\$[\d,]+(?:\.\d{1,2})?(?:\s*(?:million|billion|trillion|thousand|M|B|T|k))?", re.IGNORECASE
)

# 语料中没有真实金额达到 $10T；更大的解析结果来自格式错误的生成草稿（多出零位分组）。
# 这些值按噪声处理，避免门控报告不合理的金额。
_SANE_MAX_AMOUNT = 1e13


def _extract_max_amount(text: str) -> float:
    """提取文本中提到的最大金额。"""
    matches = AMOUNT_PATTERN.findall(text)
    if not matches:
        return 0.0

    max_amount = 0.0
    for match in matches:
        cleaned = match.replace("$", "").replace(",", "").strip()
        multiplier = 1.0
        for suffix, mult in [("trillion", 1e12), ("billion", 1e9), ("million", 1e6), ("thousand", 1e3), ("T", 1e12), ("B", 1e9), ("M", 1e6), ("k", 1e3)]:
            if suffix in cleaned:
                cleaned = cleaned.replace(suffix, "").strip()
                multiplier = mult
                break
        try:
            amount = float(cleaned) * multiplier
        except ValueError:
            continue
        if amount > _SANE_MAX_AMOUNT:
            continue
        max_amount = max(max_amount, amount)
    return max_amount


def hitl_gate_node(state: RAGState, config: RunnableConfig | None = None) -> dict:
    """根据回答内容和用户角色，判断是否需要人工审批。

    需要审批时，使用 LangGraph interrupt() 暂停图执行，并通过 PostgresSaver
    保存状态，以便从 /hitl/approve 或 /hitl/reject 接口恢复执行。

    若没有 checkpointer（配置中的 hitl_enabled=False），高风险请求必须失败关闭，
    不能在无法审批时把草稿当作已批准的回答返回。
    """
    answer = state.get("generated_answer", "")
    query = state.get("sanitized_query", "")
    user_role = state.get("user_role", "analyst")

    permissions = get_permissions(user_role)
    threshold = permissions.get("requires_hitl_above")

    if threshold is None:
        return {"requires_human_approval": False, "human_decision": None}

    # Bug F（审计）：从 query 和 answer 两处提取金额。只检查 answer 会漏掉这类情况：
    # 用户提到了高风险金额（"approve $200K transfer"），但 AI 回复了另一个数字
    #（"per policy, your director can approve up to $5K"），导致 HITL 没有触发。
    # 取两处金额的最大值，确保任一侧提到的金额超过阈值时都会触发门控。
    max_amount = max(_extract_max_amount(answer), _extract_max_amount(query))

    if max_amount > threshold:
        logger.info(f"HITL triggered: amount=${max_amount:,.0f} exceeds threshold=${threshold:,} for role={user_role}")

        # 检查是否支持 HITL 持久化（是否已配置 checkpointer）。
        hitl_enabled = (config or {}).get("metadata", {}).get("hitl_enabled", False)
        if not hitl_enabled:
            logger.error("HITL triggered but no checkpointer available; refusing to release draft")
            raise RuntimeError("Human approval is required but unavailable")

        # 暂停 graph——state 会通过 PostgresSaver 写入 checkpoint。
        # Phase 3.7：加入 submitted_at，让审批人看到请求已等待多久。审批人恢复流程时可传入
        # 字符串（"approved" / "rejected"，兼容旧版），也可传入 dict
        # {decision, decided_at, decided_by, decided_by_role, reason}，以便将审批审计信息写入 state。
        from datetime import datetime, timezone
        submitted_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        decision = interrupt({
            "type": "approval_required",
            "reason": f"Answer references ${max_amount:,.0f} which exceeds the ${threshold:,} threshold for role '{user_role}'",
            "max_amount": max_amount,
            "threshold": threshold,
            "submitted_at": submitted_at,
        })

        # 人工响应后会从这里恢复执行。注意：恢复时整个函数会从头运行，因此本地的
        # `submitted_at` 已重新计算（它是恢复调用时的 now()，不是最初暂停的时间）。
        # API 会通过 resume dict 的 "submitted_at" 字段传回原始值，以保留审计记录。
        # 只有审批人使用旧版纯字符串恢复方式时，才 fallback 到本地值。
        logger.info(f"HITL decision received: {decision}")
        if isinstance(decision, dict):
            human_decision = "approved" if decision.get("decision") == "approved" else "rejected"
            decision_at = decision.get("decided_at")
            decision_by = decision.get("decided_by")
            decision_by_role = decision.get("decided_by_role")
            decision_reason = decision.get("reason") or ""
            original_submitted_at = decision.get("submitted_at") or submitted_at
        else:
            human_decision = "approved" if decision == "approved" else "rejected"
            decision_at = None
            decision_by = None
            decision_by_role = None
            decision_reason = ""
            original_submitted_at = submitted_at

        return {
            "requires_human_approval": True,
            "human_decision": human_decision,
            "human_decision_at": decision_at,
            "human_decision_by": decision_by,
            "human_decision_by_role": decision_by_role,
            "human_decision_reason": decision_reason,
            "hitl_submitted_at": original_submitted_at,
        }

    return {"requires_human_approval": False, "human_decision": None}
