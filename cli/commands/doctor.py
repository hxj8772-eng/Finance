"""`financebench doctor` — environment preflight diagnosis.

Read-only command. Runs the full check battery from `cli.doctor` and renders
a flutter-doctor-style grouped report. Exits 0 on clean / warnings-only,
1 on any blocking failure (so it composes cleanly with shell scripts).
"""

from __future__ import annotations

import time

import typer

from cli.doctor import any_blocking_failed, render_report, run_all_checks


def doctor(
    skip_network: bool = typer.Option(
        False,
        "--skip-network",
        help="Skip PyPI / GitHub / Docker Hub reachability checks (offline mode).",
    ),
) -> None:
    """Diagnose the environment for install / runtime issues.

    Read-only. Reports system, resource, port, and network status without
    touching anything. Exits non-zero on blocking failures.
    """
    t0 = time.monotonic()
    results = run_all_checks(skip_network=skip_network)
    elapsed = time.monotonic() - t0
    render_report(results, elapsed_s=elapsed)
    if any_blocking_failed(results):
        raise typer.Exit(1)
# 0.1.8：独立运行 doctor 且检查通过（或只有警告）时，提示用户下一步操作。
# 如果由 setup 调用（通过 cli/commands/setup.py 中的 _run_doctor），则跳过此提示，
# 因为 setup 会继续自己的流程，不会经过这个命令入口。
    from cli.render import console
    console.print(
        "[dim]Next: financebench setup   (bring up the stack — wizard handles env, build, seed, verify)[/dim]"
    )
