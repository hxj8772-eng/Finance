"""financebench doctor — environment preflight checks.

Read-only diagnostic for the host environment. Catches user-side issues
(missing docker, busy ports, low disk) before the wizard touches anything.

The 0.1.x install-path campaign showed that install-time bugs are a distinct
class from runtime bugs: the boot-banner audit-first protocol catches the
latter, but install-time issues need their own probe. Doctor is that probe.
"""

from __future__ import annotations

import time

from cli.doctor.checks import (
    check_api_key,
    check_buildkit,
    check_cli_version,
    check_disk_space,
    check_docker_compose_v2,
    check_docker_installed,
    check_docker_running,
    check_git,
    check_platform,
    check_port_free,
    check_url_reachable,
)
from cli.doctor.render import (
    any_blocking_failed,
    any_warnings,
    render_clean_pass_line,
    render_report,
)
from cli.doctor.types import CheckResult, Status, Tier

__all__ = [
    "CheckResult",
    "Status",
    "Tier",
    "run_all_checks",
    "render_report",
    "render_clean_pass_line",
    "any_blocking_failed",
    "any_warnings",
]


# 最小服务栈会绑定的端口。只有 8000 端口属于阻断级问题（否则 API 无法启动）；
# 数据服务端口只作为警告显示，通常表示存在过期容器或通过 Homebrew 安装的本地服务。
_SERVICE_PORTS = [
    (8000, "api", True),       # blocking
    (6333, "qdrant", False),
    (5432, "postgres", False),
    (6380, "redis", False),
]

_NETWORK_TARGETS = [
    ("PyPI", "https://pypi.org/simple/"),
    ("GitHub", "https://github.com/"),
    ("Docker Hub", "https://registry-1.docker.io/v2/"),
]

# 网络模式下需要实际探测的 API key，格式为 (key_name, required)。
# 与 cli/commands/setup.py 中的 _API_KEY_PROMPTS 保持一致；若任一处调整了服务商的必选/可选状态，另一处也要同步。
_API_KEY_CHECKS = [
    ("OPENAI_API_KEY", True),
    ("ANTHROPIC_API_KEY", True),
    ("VOYAGE_API_KEY", False),
    ("GROQ_API_KEY", False),
]


def run_all_checks(skip_network: bool = False) -> list[CheckResult]:
    """Run every check in order. Each check times itself."""
    results: list[CheckResult] = []

    def _run(fn, *args, **kwargs):
        t0 = time.monotonic()
        r = fn(*args, **kwargs)
        r.elapsed_ms = int((time.monotonic() - t0) * 1000)
        results.append(r)

# 系统
    _run(check_platform)
    _run(check_docker_installed)
    _run(check_docker_running)
    _run(check_docker_compose_v2)
    _run(check_git)
    _run(check_buildkit)

# 资源
    _run(check_disk_space)

# 端口
    for port, service, blocking in _SERVICE_PORTS:
        _run(check_port_free, port, service, blocking=blocking)

# 网络（可跳过）
    if not skip_network:
        for name, url in _NETWORK_TARGETS:
            _run(check_url_reachable, name, url)
        _run(check_cli_version)

# 仅当网络可用且存在 .env 文件时，才实际探测 API key。
# 优先尝试 setup/upgrade 使用的仓库路径，不可用时回退到当前工作目录。
        env_path = _locate_env_file()
        for key_name, required in _API_KEY_CHECKS:
            _run(check_api_key, key_name, required, env_path)

    return results


def _locate_env_file():
    """Best-effort .env discovery for the API key checks."""
    from pathlib import Path  # noqa: PLC0415

    candidates = [
        Path.home() / ".financebench" / "repo" / ".env",
        Path.cwd() / ".env",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None
