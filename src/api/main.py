import logging
import os
import subprocess
from contextlib import asynccontextmanager
from functools import lru_cache

import psycopg
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from psycopg_pool import AsyncConnectionPool

from src.api.routes import admin, approvals, auth, chat, documents, health, hitl, ingest, rbac_probe, threads
from src.config.settings import settings

API_VERSION = "1"

logging.basicConfig(level=getattr(logging, settings.LOG_LEVEL), format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # 在调用 LLM 前设置当前环境对应的 LangSmith 项目名称。
    os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project_name

    # Sprint 7.19 日志第一层：结构化事件日志 + 启动横幅。
    # 添加 FileHandler，使 17 个 graph 节点的 logger.info 都写入 logs/run_<ts>.log，
    # 并将“实际加载的组件”打印到 stderr。
    from src.services.event_log import attach_file_handler, log_runtime_components
    attach_file_handler()
    log_runtime_components()

    # 启动检查。
    if not settings.OPENAI_API_KEY:
        logger.error("OPENAI_API_KEY is not set! Embeddings and generation will fail.")
    if not settings.GROQ_API_KEY:
        logger.warning("GROQ_API_KEY is not set. Router/grader will fall back to OpenAI.")
    if not settings.LANGCHAIN_API_KEY:
        logger.warning("LANGCHAIN_API_KEY is not set. LangSmith tracing will be disabled.")

    # Sprint 9.0：在任何读取数据库的操作之前执行 Alembic migrations。
    # roles_service 加载缓存前，roles 表（以及后续 schema）必须已存在。
    # 这里失败只记录日志，不会阻止启动：如果 Alembic 无法连接 Postgres，
    # roles_service 会 fallback 到 rbac_config 中的静态字典。
    try:
        from alembic import command
        from alembic.config import Config

        alembic_cfg = Config("alembic.ini")
        command.upgrade(alembic_cfg, "head")
        logger.info("Alembic migrations: up-to-date")
    except Exception as e:
        logger.warning("Alembic upgrade failed (continuing with static RBAC): %s", e)

    # 初始化用于持久化 HITL 状态的 PostgresSaver checkpointer。
    try:
        conninfo = settings.postgres_url
        logger.info(f"Connecting to PostgreSQL at {settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_DB}")
        pool = AsyncConnectionPool(
            conninfo=conninfo,
            min_size=1,
            max_size=5,
            open=False,
        )
        await pool.open()
        # 验证数据库连接可用。
        async with pool.connection() as conn:
            await conn.execute("SELECT 1")
        logger.info("PostgreSQL connection verified")

        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        # 使用 autocommit 连接执行初始化（CREATE INDEX CONCURRENTLY 要求 autocommit）。
        async with await psycopg.AsyncConnection.connect(conninfo, autocommit=True) as setup_conn:
            setup_checkpointer = AsyncPostgresSaver(setup_conn)
            await setup_checkpointer.setup()
        logger.info("Checkpointer tables created")

        checkpointer = AsyncPostgresSaver(pool)
        app.state.checkpointer = checkpointer
        app.state.pool = pool
        logger.info("PostgresSaver checkpointer initialized for HITL persistence")
    except Exception as e:
        logger.error(f"PostgresSaver init failed (HITL will be disabled): {e}", exc_info=True)
        app.state.checkpointer = None
        app.state.pool = None

    logger.info(f"RAG Agent API starting (environment={settings.ENVIRONMENT})")
    yield

    # 清理资源。
    if app.state.pool:
        await app.state.pool.close()
    logger.info("RAG Agent API shutting down")


app = FastAPI(
    title="FinanceBench RAG Agent API",
    description="Enterprise Financial Document Q&A with RBAC, Guardrails, and Multi-Agent Pipeline",
    version="0.3.5",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@lru_cache(maxsize=1)
def _git_sha() -> str:
    # 0.1.5：优先使用 GIT_SHA 环境变量（Docker 构建时通过 Dockerfile 的 ARG → ENV 注入，
    # 值由向导传入 --build-arg GIT_SHA=$(git rev-parse HEAD)）。容器中没有 .git/，
    # 所以 subprocess fallback 总是返回 "unknown"；此前每个运行中的容器横幅都会显示 "sha unknown"。
    env_sha = os.environ.get("GIT_SHA", "").strip()
    if env_sha and env_sha != "unknown":
        return env_sha[:12]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        return out[:12]
    except Exception:
        return "unknown"


@app.get("/version")
def version() -> dict:
    return {"api_version": API_VERSION, "semver": app.version, "git_sha": _git_sha()}


@app.get("/")
def root() -> dict:
    """Friendly entry point. The boot banner in the CLI displays the backend
    URL with rich's [underline] markup; iTerm2/Terminal auto-link it as
    clickable, and a user landing here without this route hits FastAPI's
    default 404 (`{"detail":"Not Found"}`). 0.1.1 surfaces the actual
    entry points instead so the URL is useful."""
    return {
        "name": "FinanceBench RAG Agent API",
        "api_version": API_VERSION,
        "semver": app.version,
        "try": {
            "health": f"/v{API_VERSION}/health",
            "version": "/version",
            "openapi_docs": "/docs",
            "openapi_redoc": "/redoc",
        },
        "cli": "pip install financebench-rag-agent",
        "repo": "https://github.com/Rishabhmannu/financebench-rag-agent",
    }


_routers = [health, auth, chat, ingest, hitl, admin, threads, documents, approvals, rbac_probe]

# 标准路由：使用 /v1 前缀。CLI 声明其使用 v1 API。
for r in _routers:
    app.include_router(r.router, prefix=f"/v{API_VERSION}")

# 已弃用的不带版本前缀的别名：保留一个小版本周期，确保 Sprint 9 Web 前端
#（仍调用 /auth/login 等路径）在迁移期间可以继续使用。
for r in _routers:
    app.include_router(r.router)
