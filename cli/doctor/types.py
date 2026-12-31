from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Status(Enum):
    PASS = "✓"
    WARN = "!"
    FAIL = "✗"
# 0.1.6：Rich 会把 `i` 识别为斜体标签，因此 `[i]name[/]` 会让 name 变斜体，
# 而不是原样显示标记。这里使用间隔点字符，与 cli/render.py 中的页脚分隔符保持一致。
    INFO = "·"


class Tier(Enum):
    BLOCKING = "blocking"
    WARNING = "warning"
    INFO = "info"


@dataclass
class CheckResult:
    name: str
    status: Status
    tier: Tier
    summary: str
    fix: str | None = None
    group: str = "Other"
    elapsed_ms: int = 0
    metadata: dict = field(default_factory=dict)
