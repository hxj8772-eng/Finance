"""Narrow deterministic answers to a thread owner's own approval questions."""
import re


_ENGLISH = re.compile(
    r"(?:why (?:was|is) my (?:previous|last) (?:request|approval) (?:rejected|denied)"
    r"|what (?:was|is) the (?:status|result|outcome) of my (?:previous|last) (?:request|approval)"
    r"|(?:what (?:was|is) )?my (?:previous|last) approval (?:status|result)"
    r"|why was it (?:rejected|denied))",
    re.IGNORECASE,
)
_CHINESE = re.compile(
    r"(?:(?:刚才)?为什么被拒绝了?|为何被拒绝了?|上次审批结果|上一次审批结果|上次审批状态|上一次审批状态"
    r"|(?:上次|上一次|之前的)(?:申请|请求|审批)(?:为什么|为何)被拒绝"
    r"|(?:上次|上一次|之前的)(?:申请|请求|审批)(?:的)?(?:结果|状态|拒绝原因)(?:是什么)?)"
)


def is_approval_followup(message: str) -> bool:
    """Match entire short questions, not ordinary business rejection questions."""
    question = re.sub(r"[?？!！。\s]+$", "", message.strip())
    question = re.sub(r"\s+", " ", question)
    return bool(question and len(question) <= 120 and (_ENGLISH.fullmatch(question) or _CHINESE.fullmatch(question)))


def approval_followup_answer(message: str, audit: dict | None) -> str:
    """Use only already requester-visible audit fields; never use the draft."""
    chinese = bool(re.search(r"[\u4e00-\u9fff]", message))
    if not audit:
        return "当前会话没有已完成的审批记录。" if chinese else "There is no completed approval in this conversation."
    decision = audit.get("decision")
    if decision not in ("approved", "rejected"):
        return "当前会话没有已完成的审批记录。" if chinese else "There is no completed approval in this conversation."
    reason = audit.get("reason")
    reason = reason.strip()[:500] if isinstance(reason, str) else ""
    if chinese:
        status = "已批准" if decision == "approved" else "已拒绝"
        return f"当前会话最近一次审批{status}。" + (f"审批人填写的理由：{reason}" if reason else "审批人未填写理由。")
    status = "approved" if decision == "approved" else "rejected"
    return f"The latest approval in this conversation was {status}. " + (f"Reviewer reason: {reason}" if reason else "No reviewer reason was provided.")
