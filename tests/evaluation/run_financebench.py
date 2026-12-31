"""FinanceBench Phase B — full 150-question evaluation.

Two-phase runner (mirrors run_evaluation.py):
  Phase 1 (pipeline): run each FB question through our 17-node graph pointed
    at the isolated `financebench_corpus` Qdrant collection. Cache answers +
    contexts to disk so Phase 2 can resume/re-score without re-running.
  Phase 2 (scoring): score with up to three independent judges:
    - RAGAS    (internal comparability — same metrics as our custom eval)
    - DeepEval (second LLM-judge framework — different prompts, same OpenAI
                judge model; replaces Patronus when its credit cap is exhausted)
    - Patronus fuzzy-match (external leaderboard comparability — gated by
                PATRONUS_API_KEY; will hard-fail rows with `http_402` once the
                free tier is depleted, so default to skipping it now.)

All three judges produce 0-1 per-sample scores; aggregates land in the main
output JSON, full per-sample details land in `*.<framework>.json` siblings.

Usage:
# 完整运行（pipeline + RAGAS + DeepEval；默认跳过 Patronus）。
    python tests/evaluation/run_financebench.py \
        --output tests/evaluation/eval_results/financebench_baseline.json

# 仅重新评分（pipeline 缓存已存在，且可能完整或部分完成）。
    python tests/evaluation/run_financebench.py \
        --output tests/evaluation/eval_results/financebench_baseline.json \
        --skip-pipeline

# 恢复中断的 pipeline 运行（从上次落盘的 checkpoint 继续；默认每 5 题刷新一次，
# 因此最坏情况下会丢失 5 题的进度）。
    python tests/evaluation/run_financebench.py \
        --output tests/evaluation/eval_results/financebench_baseline.json \
        --resume-pipeline

# 仅评测前 N 道题（smoke test）。
    python tests/evaluation/run_financebench.py --limit 5 --skip-patronus

# 若额度已恢复，可选择重新启用 Patronus。
    python tests/evaluation/run_financebench.py \
        --output tests/evaluation/eval_results/financebench_baseline.json \
        --enable-patronus
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

# 在导入任何直接读取 os.environ.get() 的模块之前，先将 .env 加载到 os.environ
#（例如 src/services/result_cache.py 读取 RESULT_CACHE_REDIS_PORT）。
# Settings 类中的 pydantic-settings 会用 .env 填充 settings.* 字段，但不会同步修改 os.environ；
# 因此直接读取环境变量的代码仍会看到默认值（例如 Redis 端口 6379，而不是宿主机映射的 6380），
# 从而导致结果缓存失效并强制检索走 FALLBACK 路径。
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from langchain_core.messages import HumanMessage
from tqdm import tqdm

from src.config.settings import settings
from src.graph.builder import build_graph
from src.services.company_registry import canonical_company_slug
from tests.evaluation.analysis_utils import build_slice_summary, extract_contamination_buckets, is_refusal
from tests.evaluation.eval_config import EVALUATOR_MODEL

# --- 将密钥同步到直接读取 os.environ 的库 ---
if settings.OPENAI_API_KEY and not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = settings.OPENAI_API_KEY
if settings.PATRONUS_API_KEY and not os.environ.get("PATRONUS_API_KEY"):
    os.environ["PATRONUS_API_KEY"] = settings.PATRONUS_API_KEY

# --- 降低冗长日志输出，避免遮挡 tqdm 进度条 ---
_NOISY = [
    "httpx", "httpcore", "presidio-analyzer", "presidio-anonymizer",
    "openai", "langchain", "langchain_core", "langgraph",
    "qdrant_client", "py.warnings", "urllib3", "llm_guard", "patronus",
]
for _n in _NOISY:
    logging.getLogger(_n).setLevel(logging.WARNING)
for _m in ["src.graph.nodes", "src.services"]:
    logging.getLogger(_m).setLevel(logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")
warnings.filterwarnings("ignore", category=UserWarning, module="qdrant_client")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Sprint 7.19 日志第 1 层：添加文件 handler，将 17 个 graph 节点中的 46 条 logger.info
# 除写入 stderr 外，也记录到 logs/run_<timestamp>.log。立即打印运行组件启动横幅，
# 这样任何静默 fallback 问题（例如 Sprint 7.19 的 reranker 类问题）都会出现在每次评测日志开头。
from src.services.event_log import attach_file_handler, log_runtime_components, current_fb_id
attach_file_handler()
log_runtime_components()

FB_DATA_DIR = Path("data/raw/financebench")
FB_QA_PATH = FB_DATA_DIR / "financebench_open_source.jsonl"
FB_COLLECTION_DEFAULT = "financebench_corpus"


def _git_state() -> dict:
    """Return current git SHA and dirty status (best-effort; non-fatal on failure)."""
    info: dict = {"sha": None, "dirty": None, "branch": None}
    try:
        info["sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        info["dirty"] = bool(out)
    except Exception:
        pass
    try:
        info["branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        pass
    return info


def _settings_snapshot() -> dict:
    """Capture eval-relevant settings for reproducibility. Read from `settings`
    (Pydantic) plus a few raw env-var lookups for the on-disk-only patches.

    These get embedded in every pipeline cache so two runs can be PROVEN to
    have used identical configuration post-hoc.
    """
    snap: dict = {
        "FORCE_OPENAI_ONLY": settings.FORCE_OPENAI_ONLY,
        "QDRANT_HOST": settings.QDRANT_HOST,
        "QDRANT_PORT": settings.QDRANT_PORT,
    }
    for k in (
        "RETRIEVAL_TOP_K",
        "RERANKER_TOP_K",
        "MAX_RETRIEVAL_RETRIES",
        "MAX_GENERATION_RETRIES",
        "GRADING_MIN_RELEVANT_CHUNKS",
        "ENABLE_DETERMINISTIC_VALIDATOR",
        "VALIDATOR_MIN_KEEP",
        "ENABLE_LTR_GATE",
        "ENABLE_SELECTIVE_RETRIEVAL_EVALUATOR",
        "RETRIEVAL_EVALUATOR_MIN_CONFIDENCE",
        "ENABLE_MULTI_HYDE",
        "MULTI_HYDE_N",
        "MULTI_HYDE_MODEL",
        "MULTI_HYDE_TEMPERATURE",
        "OPENAI_FALLBACK_MODEL",
        "GENERATOR_MODEL",
        "HALLUCINATION_MODEL",
        "ROUTER_MODEL",
        "GRADER_MODEL",
        "USE_LLAMA_GRADER",
        "LLAMA_GRADER_PROVIDER",
        "LLAMA_GRADER_MODEL_OPENROUTER",
        "LLAMA_GRADER_MODEL_FIREWORKS",
    ):
        snap[k] = getattr(settings, k, None)
# 仅由环境变量控制的参数（MPS 稳定性补丁不经过 Settings）。
# 记录“实际生效值”，即应用代码内置默认值后的结果，而非直接记录环境变量查询值。
# 这样缓存配置含义明确（例如未设置 RERANKER_DEVICE 时，代码实际使用的是 "cpu"，而不是 "null"）。
# 默认值需与源文件保持一致：
#   src/services/reranker_service.py：DEFAULT_DEVICE（默认设备）= "cpu"
#   src/services/guardrails_service.py：LLM_GUARD_USE_ONNX 默认值为 "1"
#   src/services/guardrails_service.py：RAG_DISABLE_LLM_GUARD 未设置时默认值为 "0"
    snap["RERANKER_DEVICE"] = os.environ.get("RERANKER_DEVICE", "cpu")
    snap["LLM_GUARD_USE_ONNX"] = os.environ.get("LLM_GUARD_USE_ONNX", "1")
    snap["RAG_DISABLE_LLM_GUARD"] = os.environ.get("RAG_DISABLE_LLM_GUARD", "0")
    return snap


def _llm_guard_runtime_status() -> str:
    """Probe whether LLM Guard's PromptInjection scanner actually loads at runtime.

    Returns one of: "active" (loaded successfully), "disabled" (the scanner
    chose to disable itself, e.g. due to missing optimum/ONNX backend), or
    "error: <type>" if probing itself raised. Recorded in run_metadata so a
    silent disable (which is a real possibility on systems without optimum
    installed) is visible in the cache and not a hidden assumption.
    """
    try:
        from src.services.guardrails_service import _get_injection_scanner
        scanner = _get_injection_scanner()
        return "active" if scanner is not None else "disabled"
    except Exception as e:
        return f"error: {type(e).__name__}"


def _qdrant_collection_info(collection: str) -> dict:
    """Return point count + payload schema fingerprint for a Qdrant collection.

    Used both as a pre-flight check (collection exists, has data) and as
    reproducibility metadata embedded in the cache (so we can verify both
    runs queried identically-sized collections post-hoc).
    """
    try:
        from src.services.vector_store import get_qdrant_client
        client = get_qdrant_client()
        all_collections = {c.name for c in client.get_collections().collections}
        if collection not in all_collections:
            return {"exists": False, "point_count": 0, "available": sorted(all_collections)}
        info = client.get_collection(collection)
        return {
            "exists": True,
            "point_count": int(info.points_count or 0),
            "indexed_vectors": int(info.indexed_vectors_count or 0),
            "status": getattr(info, "status", None) and str(info.status),
        }
    except Exception as e:
        return {"exists": False, "point_count": 0, "error": f"{type(e).__name__}: {str(e)[:200]}"}


def _preflight_checks(collection: str, judge_model: str) -> dict:
    """Pre-flight validation. Fail fast (in seconds) instead of failing 75 min in.

    Checks:
      - OPENAI_API_KEY is set
      - Qdrant collection exists and has > 0 points
      - FB ground-truth JSONL is readable
      - Probe OpenAI with a single 1-token completion to confirm the key works
        and the judge model is accessible (catches stale/expired keys, account
        billing issues, model deprecation early)

    Returns the qdrant collection info dict (used downstream for reproducibility
    metadata). Exits via SystemExit on failure.
    """
    failures: list[str] = []
    if not settings.OPENAI_API_KEY:
        failures.append("OPENAI_API_KEY not set in environment / .env")
    if not FB_QA_PATH.exists():
        failures.append(f"FinanceBench ground truth not found: {FB_QA_PATH}")

    qinfo = _qdrant_collection_info(collection)
    if not qinfo.get("exists"):
        avail = qinfo.get("available", "(unknown)")
        err = qinfo.get("error", "")
        failures.append(f"Qdrant collection '{collection}' not found. Available: {avail}. {err}")
    elif qinfo.get("point_count", 0) == 0:
        failures.append(f"Qdrant collection '{collection}' exists but is empty (0 points)")

    if not failures and settings.OPENAI_API_KEY:
        try:
            from openai import OpenAI
            probe_client = OpenAI(api_key=settings.OPENAI_API_KEY, timeout=15.0)
# 只生成 1 个 token，费用几乎为零（约 $0.000001），但可验证整套链路：key 有效、账单正常且模型可访问。
            probe_client.chat.completions.create(
                model=judge_model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=1,
            )
        except Exception as e:
            failures.append(f"OpenAI probe failed (model={judge_model}): {type(e).__name__}: {str(e)[:200]}")

    if failures:
        print()
        print("=" * 70)
        print("PRE-FLIGHT CHECK FAILURES — aborting before pipeline phase")
        print("=" * 70)
        for f in failures:
            print(f"  ✗ {f}")
        print()
        sys.exit(1)

    print(f"Pre-flight: OK  (Qdrant '{collection}' has {qinfo.get('point_count')} points)")
    return qinfo


def _maybe_empty_mps_cache() -> None:
    """Periodic MPS-cache eviction so PyTorch's accumulated allocations don't
    crowd out the unified memory pool on Apple Silicon. No-op on systems
    without MPS (Linux / Intel Mac / non-PyTorch environments).
    """
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _load_dataset(limit: int | None = None) -> list[dict]:
    if not FB_QA_PATH.exists():
        print(f"ERROR: {FB_QA_PATH} missing. Run scripts/internal/data_prep/download_financebench.py first.")
        sys.exit(1)
    data = [json.loads(line) for line in open(FB_QA_PATH)]
    if limit:
        data = data[:limit]
    logger.info(f"Loaded {len(data)} FinanceBench questions")
    return data


def _build_initial_state(question: str) -> dict:
    """Admin role, no HITL. Matches run_evaluation.py pattern."""
    return {
        "messages": [HumanMessage(content=question)],
        "user_id": "financebench_runner",
        "user_role": "admin",
        "allowed_doc_types": [],
        "guardrail_status": "clean",
        "detected_pii_entities": [],
        "sanitized_query": "",
        "query_intent": "",
        "target_company": None,
        "target_fiscal_year": None,
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "retrieval_query": "",
        "relevant_chunks": [],
        "grading_results": [],
        "generated_answer": "",
        "hallucination_status": "",
        "hallucination_score": 0.0,
        "requires_human_approval": False,
        "human_decision": None,
        "retrieval_retry_count": 0,
        "generation_retry_count": 0,
        "final_response": "",
        "response_metadata": {},
    }


def _pipeline_cache_path(output_path: Path) -> Path:
    return output_path.with_suffix(".pipeline.json")


def _write_cache_atomic(
    cache_path: Path,
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    pipeline_time_seconds: float,
    complete: bool,
    run_metadata: dict | None = None,
) -> None:
    """Atomic cache write via temp-file-then-rename.

    Used for both the periodic in-flight flush and the final post-run write.
    `complete=False` marks partial caches so `--resume-pipeline` knows it's safe
    to pick up from there; `complete=True` marks a full run that should not be
    resumed (re-running with `--resume-pipeline` against a complete cache is a
    no-op — it loads the full cache and skips the pipeline phase).

    `run_metadata` carries reproducibility fingerprints (git SHA, settings
    snapshot, qdrant collection state, judge/generator model names). Embedded
    in the cache so two runs can be PROVEN to have used identical config
    post-hoc — critical for the pypdf-vs-docling comparison fairness claim.
    """
    payload = {
        "questions": questions,
        "answers": answers,
        "contexts": contexts,
        "pipeline_time_seconds": round(pipeline_time_seconds, 1),
        "complete": complete,
        "n_done": len(answers),
        "n_total": len(questions),
    }
    if run_metadata is not None:
        payload["run_metadata"] = run_metadata
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(cache_path)  # 在 POSIX 系统上以原子方式执行。


def run_pipeline_phase(
    dataset: list[dict],
    collection: str,
    cache_path: Path | None = None,
    flush_every: int = 5,
    seed_answers: list[str] | None = None,
    seed_contexts: list[list[str]] | None = None,
    seed_elapsed_seconds: float = 0.0,
    run_metadata: dict | None = None,
) -> tuple[list[str], list[list[str]]]:
    """Run each FB question through the graph pointed at the given FB collection.

    We temporarily override the Qdrant collection name via settings (monkeypatch
    for the duration of the run). The graph is built once and reused; checkpointing
    is off (thread_id unique per question so no state leaks between questions).

    Resilience features:
      - Periodic atomic cache flush every `flush_every` questions (so a crash
        loses at most flush_every questions of work). Also flushes on Ctrl-C.
      - `seed_answers`/`seed_contexts` let `--resume-pipeline` pre-populate the
        first N entries; the loop skips those and continues from question N+1.
      - `seed_elapsed_seconds` accumulates wall-clock across resumed sessions so
        the reported pipeline_time reflects total work, not just this session.
    """
    questions = [r["question"] for r in dataset]
    answers = list(seed_answers or [])
    contexts = list(seed_contexts or [])
    start_idx = min(len(answers), len(contexts), len(dataset))
    answers = answers[:start_idx]
    contexts = contexts[:start_idx]
    if start_idx:
        logger.info(f"Resuming pipeline from question {start_idx + 1}/{len(dataset)}")

    original_collection = settings.QDRANT_COLLECTION
    settings.QDRANT_COLLECTION = collection
    session_start = time.time()

# 如果运行过程中 Anthropic 额度不足或认证失败，generator_node 和
# hallucination_checker_node 会在内部捕获异常并返回预设的 “I encountered an error...” 字符串。
# 此时 graph.invoke 虽然成功，但答案无效；若将其写入缓存，--resume-pipeline 重试时会跳过该题。
# 因此通过字符串匹配检测；连续出现 3 个无效答案时，以 complete=False 正常中止，
# 使用户补充额度后只需恢复评测尚未完成的题目。
    QUOTA_ERROR_MARKERS = (
        "I encountered an error generating a response",
# 如果节点级异常处理器产生的其他 LLM fallback 字符串最终出现在答案中，也应加入这里检测。
    )
    QUOTA_ABORT_THRESHOLD = 3

    def _looks_like_quota_failure(answer: str) -> bool:
        return any(marker in (answer or "") for marker in QUOTA_ERROR_MARKERS)

    try:
        graph = build_graph(checkpointer=None)
        failures = 0
        consecutive_quota_failures = 0
        remaining = dataset[start_idx:]
        pbar = tqdm(
            remaining,
            desc="FB pipeline",
            unit="q",
            ncols=100,
            initial=start_idx,
            total=len(dataset),
        )
        for offset, rec in enumerate(pbar):
            i = start_idx + offset
            q = rec["question"]
            pbar.set_postfix_str(f"{rec['company'][:15]} | {q[:30]}")
            state = _build_initial_state(q)
            config = {
                "configurable": {"thread_id": f"fb_{rec['financebench_id']}"},
                "metadata": {"hitl_enabled": False},
            }
# 设置 ContextVar，使 graph 节点中的 event_log.emit() 自动为每个事件添加当前题目的 fb_id，
# 无需在节点间额外传递该字段。
            fb_id_token = current_fb_id.set(rec["financebench_id"])
            try:
                result = graph.invoke(state, config=config)
                ans = result.get("final_response", "")
                chunks = [c["content"] for c in result.get("relevant_chunks", []) if "content" in c]
            except Exception as e:
                failures += 1
                tqdm.write(f"  [FAIL {failures}] Q{i + 1} {rec['financebench_id']}: {type(e).__name__}: {str(e)[:100]}")
                ans = ""
                chunks = []
            finally:
                current_fb_id.reset(fb_id_token)

# 额度失败检测：捕获 LLM 节点层面的 fallback，避免其悄悄污染恢复运行所需的缓存。
            if _looks_like_quota_failure(ans):
                consecutive_quota_failures += 1
                tqdm.write(
                    f"  ⚠ Q{i + 1} {rec['financebench_id']}: looks like LLM quota/auth failure "
                    f"(consecutive: {consecutive_quota_failures}/{QUOTA_ABORT_THRESHOLD}). "
                    f"NOT caching — resume will retry this question."
                )
                if consecutive_quota_failures >= QUOTA_ABORT_THRESHOLD:
                    if cache_path is not None:
                        _write_cache_atomic(
                            cache_path,
                            questions=questions,
                            answers=answers,
                            contexts=contexts,
                            pipeline_time_seconds=seed_elapsed_seconds + (time.time() - session_start),
                            complete=False,
                            run_metadata=run_metadata,
                        )
# 根据 .pipeline.json 缓存路径推导对应的 --output JSON 文件路径。
                    output_hint = (
                        str(cache_path).replace(".pipeline.json", ".json")
                        if cache_path else "<your output.json>"
                    )
                    raise SystemExit(
                        f"\n❌ ABORT: {QUOTA_ABORT_THRESHOLD} consecutive answers look like LLM "
                        f"quota/auth failures.\n"
                        f"   Most likely cause: Anthropic credit balance exhausted or API key invalid.\n"
                        f"   Cache flushed at q{len(answers)}/{len(dataset)} with complete=false.\n"
                        f"   After fixing the issue (e.g. recharge Anthropic credits), resume with:\n"
                        f"     python tests/evaluation/run_financebench.py --resume-pipeline \\\n"
                        f"       --output {output_hint} \\\n"
                        f"       --collection <same-collection> ...\n"
                    )
# 不要追加无效答案；恢复运行时会重试该题。
                continue
            else:
                consecutive_quota_failures = 0

            answers.append(ans)
            contexts.append(chunks if chunks else [""])

# 定期清理 MPS 缓存，防止 Apple Silicon 的统一内存压力随着题目运行不断累积。
# 操作开销很低（约几毫秒），但对超过约 50 题的运行非常重要。
            _maybe_empty_mps_cache()

# 每处理 `flush_every` 道题就刷新一次部分缓存，确保崩溃时丢失的工作量不超过该数量。
# 使用原子重命名，避免磁盘上的文件只写入了一半。
            if cache_path is not None and (i + 1) % flush_every == 0:
                _write_cache_atomic(
                    cache_path,
                    questions=questions,
                    answers=answers,
                    contexts=contexts,
                    pipeline_time_seconds=seed_elapsed_seconds + (time.time() - session_start),
                    complete=False,
                    run_metadata=run_metadata,
                )
        pbar.close()
        if failures:
            logger.warning(f"{failures}/{len(remaining)} questions failed during this session")
        return answers, contexts
    except KeyboardInterrupt:
# 向上抛出中断前先刷新缓存，确保 Ctrl-C 最多只会丢失 `flush_every` 道题的工作量。
        if cache_path is not None:
            _write_cache_atomic(
                cache_path,
                questions=questions,
                answers=answers,
                contexts=contexts,
                pipeline_time_seconds=seed_elapsed_seconds + (time.time() - session_start),
                complete=False,
                run_metadata=run_metadata,
            )
            logger.warning(f"Interrupted; partial cache flushed ({len(answers)}/{len(dataset)} done): {cache_path}")
        raise
    finally:
        settings.QDRANT_COLLECTION = original_collection


def build_diagnostics(dataset: list[dict], answers: list[str], contexts: list[list[str]], pass_labels: list[bool] | None = None) -> dict:
    """Build phase-0 diagnostics for FinanceBench runs."""
    n = len(dataset)
    refusals = sum(1 for a in answers if is_refusal(a))
    refusal_rate = refusals / n if n else 0.0

    target_companies = [canonical_company_slug(r.get("company")) for r in dataset]
    target_years = []
    for rec in dataset:
        period = str(rec.get("doc_period", "")).strip()
        target_years.append(int(period) if period.isdigit() else None)

    contamination = extract_contamination_buckets(
        queries=[r["question"] for r in dataset],
        contexts=contexts,
        target_companies=target_companies,
        target_years=target_years,
    )
    slice_summary = build_slice_summary(
        questions=[r["question"] for r in dataset],
        answers=answers,
        pass_labels=pass_labels,
    )

    answered = n - refusals
    pass_when_answered = None
    if pass_labels is not None and answered > 0:
        answered_passes = sum(
            1
            for i, a in enumerate(answers)
            if not is_refusal(a) and i < len(pass_labels) and pass_labels[i]
        )
        pass_when_answered = answered_passes / answered

    return {
        "refusal_rate": refusal_rate,
        "refusal_count": refusals,
        "pass_when_answered": pass_when_answered,
        "slice_summary": slice_summary,
        "contamination": contamination,
    }


def score_with_ragas(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
    evaluator_model: str = EVALUATOR_MODEL,
    per_sample_output_path: Path | None = None,
) -> dict:
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    from src.services.cost_tracker import get_cost_handler

# 为 judge LLM 包装费用追踪 callback，使 RAGAS judge 的费用也与 generator/hallucination 的费用
# 一起记录到 cost_log.jsonl。
    evaluator_llm = LangchainLLMWrapper(
# Sprint 8e 修复 A：设置 `seed=42`，使 RAGAS judge 调用和 pipeline 中其他路由到 gpt-4o-mini 的调用一样可复现。
        ChatOpenAI(model=evaluator_model, seed=42, callbacks=[get_cost_handler()])
    )
    metrics = [
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(llm=evaluator_llm),
        ContextPrecision(llm=evaluator_llm),
        ContextRecall(llm=evaluator_llm),
    ]
    samples = [
        SingleTurnSample(user_input=q, response=a, retrieved_contexts=c, reference=gt)
        for q, a, c, gt in zip(questions, answers, contexts, ground_truths)
    ]
    dataset = EvaluationDataset(samples=samples)
    logger.info(f"RAGAS scoring {len(samples)} samples ({evaluator_model} judge)...")
    results = evaluate(dataset=dataset, metrics=metrics, show_progress=True)
    df = results.to_pandas()

    if per_sample_output_path is not None:
# 保存每个样本的分数，供后处理步骤合并到复核结果中。Pandas 的 .to_dict('records') 会返回字典列表。
        per_sample_records = df[
            ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        ].to_dict("records")
        per_sample_payload = {
            "judge_model": evaluator_model,
            "n_samples": len(per_sample_records),
            "per_sample": per_sample_records,
        }
        per_sample_output_path.parent.mkdir(parents=True, exist_ok=True)
        per_sample_output_path.write_text(json.dumps(per_sample_payload, indent=2))
        logger.info(f"RAGAS per-sample scores saved to {per_sample_output_path}")

    return {
        "faithfulness": float(df["faithfulness"].mean()),
        "answer_relevancy": float(df["answer_relevancy"].mean()),
        "context_precision": float(df["context_precision"].mean()),
        "context_recall": float(df["context_recall"].mean()),
    }


def score_with_deepeval(
    cache_path: Path,
    deepeval_output_path: Path,
    limit: int | None = None,
    judge_model: str = EVALUATOR_MODEL,
    concurrency: int = 4,
) -> dict:
    """Run DeepEval's four RAG metrics via the standalone scorer script.

    Kept out-of-process for the same reason as Patronus: DeepEval's metrics own
    their own asyncio event loop + global posthog/sentry side-effects, and
    spawning them from inside a long-lived runner that already has its own
    asyncio context (LangGraph + httpx + qdrant) is fragile. Subprocess gives a
    clean event-loop boundary and lets us rerun/resume independently.
    """
    cmd = [
        sys.executable,
        "scripts/internal/eval/score_deepeval.py",
        "--cache",
        str(cache_path),
        "--output",
        str(deepeval_output_path),
        "--judge-model",
        judge_model,
        "--concurrency",
        str(concurrency),
        "--resume",
    ]
    if limit:
        cmd.extend(["--limit", str(limit)])
    logger.info(f"DeepEval scoring via standalone helper (judge={judge_model}, concurrency={concurrency})...")
    subprocess.run(cmd, check=True)

    try:
        payload = json.loads(deepeval_output_path.read_text())
        agg = payload.get("aggregate", {})
        return {
            "faithfulness": agg.get("faithfulness"),
            "answer_relevancy": agg.get("answer_relevancy"),
            "contextual_precision": agg.get("contextual_precision"),
            "contextual_recall": agg.get("contextual_recall"),
            "n_samples": int(payload.get("n_samples", 0)),
            "n_samples_with_metric_errors": int(payload.get("n_samples_with_metric_errors", 0)),
            "judge_model": payload.get("judge_model", judge_model),
            "output_file": str(deepeval_output_path),
        }
    except Exception as e:
        logger.warning(f"Could not parse DeepEval output: {e}")
        return {"deepeval_error": str(e), "n_samples": 0}


def score_with_patronus(
    cache_path: Path,
    patronus_output_path: Path,
    limit: int | None = None,
    patronus_evaluator: str = "judge",
    patronus_criteria: str = "patronus:fuzzy-match",
) -> dict:
    """Run Patronus fuzzy-match via direct REST helper script.

    We intentionally avoid Patronus SDK here due to observed OpenTelemetry
    incompatibility in our env; `scripts/internal/eval/score_patronus.py` uses `/v1/evaluate`
    directly and supports retries/resume.
    """
    if not settings.PATRONUS_API_KEY:
        logger.warning("PATRONUS_API_KEY not set — skipping Patronus scoring")
        return {"skipped": True}
    if patronus_evaluator != "judge" or patronus_criteria != "patronus:fuzzy-match":
        logger.warning(
            "REST helper currently supports judge=judge + criteria=patronus:fuzzy-match only; "
            "ignoring custom Patronus evaluator/criteria overrides."
        )

    cmd = [
        sys.executable,
        "scripts/internal/eval/score_patronus.py",
        "--cache",
        str(cache_path),
        "--output",
        str(patronus_output_path),
        "--resume",
    ]
    if limit:
        cmd.extend(["--limit", str(limit)])
    logger.info(
        f"Patronus scoring via REST helper "
        f"(evaluator={patronus_evaluator}, criteria={patronus_criteria})..."
    )
    subprocess.run(cmd, check=True)

    try:
        payload = json.loads(patronus_output_path.read_text())
        agg = payload.get("aggregate", {})
        pass_rate = agg.get("pass_rate")
        return {
            "patronus_fuzzy_match_pass_rate": float(pass_rate) if pass_rate is not None else float("nan"),
            "n_samples": int(payload.get("n_samples", 0)),
            "n_valid": int(payload.get("n_valid", 0)),
            "n_errors": int(payload.get("n_errors", 0)),
            "output_file": str(patronus_output_path),
        }
    except Exception as e:
        logger.warning(f"Could not parse Patronus REST output: {e}")
        return {"patronus_error": str(e), "n_samples": 0}


def score_correctness(
    dataset: list[dict],
    answers: list[str],
    output_path: Path,
    judge_model: str = EVALUATOR_MODEL,
    concurrency: int = 6,
) -> dict:
    """Local LLM-judge correctness scorer — replaces Patronus fuzzy-match.

    For each (question, generated_answer, gold_answer), asks the judge whether
    the generated answer conveys the same factual content as the gold. Strict:
    wrong numbers / wrong units / refusals all count as FAIL.

    Returns aggregate stats + writes per-sample data (fb_id, gold, generated,
    pass, reason) to `output_path`. The per-sample shape mirrors Patronus so
    downstream tooling can swap.
    """
    from concurrent.futures import ThreadPoolExecutor
    from langchain_openai import ChatOpenAI
    from pydantic import BaseModel, Field

    from src.services.cost_tracker import get_cost_handler

    class _Verdict(BaseModel):
        passed: bool = Field(description="True iff the generated answer conveys the same factual content as the gold.")
        reason: str = Field(description="One sentence: what matched or what was wrong.")

    judge_prompt = (
        "You are evaluating whether a generated answer correctly answers a financial question, "
        "given a gold reference answer extracted from the source document.\n\n"
        "Be strict. Mark PASS only if the generated answer conveys the same factual content as the gold. Mark FAIL for:\n"
        "- Wrong numbers (e.g. gold says $1577, generated says $1500)\n"
        "- Wrong units (millions vs billions, % vs decimal)\n"
        "- Wrong direction (increase vs decrease, gain vs loss)\n"
        "- Refusal to answer or 'insufficient information' when gold has a clear answer\n"
        "- Vague/non-specific response when gold is specific\n\n"
        "Allow minor formatting differences ('$1,577' vs '1577 million USD' is OK if both clearly mean the same).\n\n"
        "Question: {question}\nGold answer: {gold}\nGenerated answer: {generated}"
    )

# Sprint 8e 修复 A：设置 `seed=42`，确保正确性判定可复现。
    judge = ChatOpenAI(model=judge_model, temperature=0.0, seed=42, callbacks=[get_cost_handler()])
    structured = judge.with_structured_output(_Verdict)

    def _judge_one(rec: dict, generated: str) -> dict:
        prompt = judge_prompt.format(
            question=rec.get("question", ""),
            gold=rec.get("answer", ""),
            generated=generated or "",
        )
        try:
            v: _Verdict = structured.invoke(prompt)
            return {
                "fb_id": rec.get("financebench_id"),
                "company": rec.get("company"),
                "question": rec.get("question"),
                "answer": generated,
                "gold": rec.get("answer"),
                "pass": bool(v.passed),
                "reason": v.reason,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "fb_id": rec.get("financebench_id"),
                "company": rec.get("company"),
                "question": rec.get("question"),
                "answer": generated,
                "gold": rec.get("answer"),
                "pass": False,
                "reason": f"judge_error: {type(exc).__name__}: {str(exc)[:200]}",
                "error": True,
            }

    logger.info(f"Correctness scoring {len(dataset)} samples ({judge_model} judge)...")
    pairs = list(zip(dataset, answers))
    per_sample: list[dict] = [None] * len(pairs)  # type: ignore[list-item]
    with ThreadPoolExecutor(max_workers=concurrency) as pool, tqdm(
        total=len(pairs), desc="Correctness", unit="q"
    ) as bar:
        futures = {pool.submit(_judge_one, rec, ans): i for i, (rec, ans) in enumerate(pairs)}
        for fut in futures:
            pass  # 后续的 submission 已在上方同步完成。
        for fut in list(futures.keys()):
            i = futures[fut]
            per_sample[i] = fut.result()
            bar.update(1)

    n = len(per_sample)
    n_pass = sum(1 for s in per_sample if s.get("pass"))
    n_err = sum(1 for s in per_sample if s.get("error"))
    pass_rate = n_pass / n if n else 0.0
    aggregate = {
        "judge_model": judge_model,
        "n_samples": n,
        "n_pass": n_pass,
        "n_errors": n_err,
        "pass_rate": pass_rate,
    }
    output_path.write_text(json.dumps({"aggregate": aggregate, "per_sample": per_sample}, indent=2))
    return {
        "pass_rate": pass_rate,
        "n_samples": n,
        "n_pass": n_pass,
        "n_errors": n_err,
        "judge_model": judge_model,
        "output_file": str(output_path),
        "_pass_labels": [bool(s.get("pass")) for s in per_sample],  # 供 build_diagnostics 使用，写入前会移除此字段。
    }


def main():
    parser = argparse.ArgumentParser(description="FinanceBench full 150-Q evaluation")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output JSON path")
    parser.add_argument(
        "--collection",
        default=FB_COLLECTION_DEFAULT,
        help=f"Qdrant collection to query (default: {FB_COLLECTION_DEFAULT})",
    )
    parser.add_argument("--skip-pipeline", action="store_true", help="Reuse cached pipeline output (full skip)")
    parser.add_argument(
        "--resume-pipeline",
        action="store_true",
        help="If a partial pipeline cache exists (complete=false), continue from where it left off",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=5,
        help="Flush partial pipeline cache every N questions (default: 5; lower = safer, more disk I/O)",
    )
    parser.add_argument("--skip-ragas", action="store_true", help="Skip RAGAS scoring")
    parser.add_argument(
        "--skip-deepeval",
        action="store_true",
        help="Skip DeepEval scoring (default: run)",
    )
# 免费额度用尽期间默认关闭 Patronus。额度恢复后，可传入 --enable-patronus 重新启用。
    parser.add_argument("--skip-patronus", action="store_true", default=True, help="Skip Patronus scoring (default: True)")
    parser.add_argument(
        "--enable-patronus",
        dest="skip_patronus",
        action="store_false",
        help="Enable Patronus fuzzy-match scoring (requires PATRONUS_API_KEY + credits)",
    )
    parser.add_argument(
        "--skip-correctness",
        action="store_true",
        help="Skip the local correctness LLM-judge (default: run; cheap drop-in for Patronus pass labels)",
    )
    parser.add_argument(
        "--correctness-judge-model",
        default=EVALUATOR_MODEL,
        help=f"Correctness judge model (default: {EVALUATOR_MODEL})",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only run first N questions")
    parser.add_argument(
        "--ragas-judge-model",
        default=EVALUATOR_MODEL,
        help=f"RAGAS judge model id (default: {EVALUATOR_MODEL})",
    )
    parser.add_argument(
        "--deepeval-judge-model",
        default=EVALUATOR_MODEL,
        help=f"DeepEval judge model id (default: {EVALUATOR_MODEL})",
    )
    parser.add_argument(
        "--deepeval-concurrency",
        type=int,
        default=6,
        help="DeepEval concurrent samples (default: 6 — well under OpenAI tier-1 cap)",
    )
    parser.add_argument(
        "--patronus-evaluator",
        default="judge",
        help="Patronus evaluator alias (e.g., judge, judge-small, judge-large)",
    )
    parser.add_argument(
        "--patronus-criteria",
        default="patronus:fuzzy-match",
        help="Patronus criteria/evaluator id (default: patronus:fuzzy-match)",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    cache_path = _pipeline_cache_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = _load_dataset(limit=args.limit)
    questions = [r["question"] for r in dataset]
    ground_truths = [r["answer"] for r in dataset]

# --- 运行前检查（复用缓存时跳过，因为之前已确认检查通过）---
    qdrant_info: dict | None = None
    if not args.skip_pipeline:
        qdrant_info = _preflight_checks(args.collection, args.ragas_judge_model)

# --- 将可复现性元数据写入 pipeline 缓存，以便事后证明两次运行使用了相同配置。
    run_metadata = {
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": _git_state(),
        "settings": _settings_snapshot(),
        "qdrant_collection": args.collection,
        "qdrant_collection_info": qdrant_info,
        "ragas_judge_model": args.ragas_judge_model,
        "deepeval_judge_model": args.deepeval_judge_model,
        "deepeval_concurrency": args.deepeval_concurrency,
        "flush_every": args.flush_every,
        "n_samples_requested": len(dataset),
        "limit": args.limit,
# 探测 LLM Guard 是否实际加载——环境变量可能为 "1"，但如果缺少 optimum/ONNX 后端，运行时仍可能禁用它。
# 记录实际状态。
        "llm_guard_runtime_status": _llm_guard_runtime_status() if not args.skip_pipeline else "skipped",
    }

# --- Pipeline 阶段（或从缓存加载结果）---
    if args.skip_pipeline:
        if not cache_path.exists():
            print(f"ERROR: --skip-pipeline set but no cache at {cache_path}")
            sys.exit(1)
        logger.info(f"Loading pipeline cache from {cache_path}")
        cached = json.loads(cache_path.read_text())
        answers = cached["answers"]
        contexts = cached["contexts"]
        pipeline_time = cached.get("pipeline_time_seconds", 0.0)
    else:
        logger.info(f"Pipeline targeting Qdrant collection: {args.collection}")
# 恢复运行：若存在 complete=false 的部分缓存且设置了 --resume-pipeline，则复用已完成题目的答案。
        seed_answers: list[str] = []
        seed_contexts: list[list[str]] = []
        seed_elapsed = 0.0
        if args.resume_pipeline and cache_path.exists():
            cached = json.loads(cache_path.read_text())
            if cached.get("complete"):
                logger.info(f"--resume-pipeline: cache at {cache_path} is already complete; using --skip-pipeline path")
                answers = cached["answers"]
                contexts = cached["contexts"]
                pipeline_time = cached.get("pipeline_time_seconds", 0.0)
                seed_answers = answers  # 向下游传递“跳过 pipeline”的信号。
            else:
                seed_answers = cached.get("answers", [])
                seed_contexts = cached.get("contexts", [])
                seed_elapsed = cached.get("pipeline_time_seconds", 0.0)
                n_done = min(len(seed_answers), len(seed_contexts), len(dataset))
                logger.info(f"--resume-pipeline: partial cache has {n_done}/{len(dataset)} done; resuming")

# 仅当没有完整缓存时才运行 pipeline。
        if not (args.resume_pipeline and cache_path.exists() and json.loads(cache_path.read_text()).get("complete")):
            start = time.time()
            answers, contexts = run_pipeline_phase(
                dataset,
                collection=args.collection,
                cache_path=cache_path,
                flush_every=args.flush_every,
                seed_answers=seed_answers,
                seed_contexts=seed_contexts,
                seed_elapsed_seconds=seed_elapsed,
                run_metadata=run_metadata,
            )
            pipeline_time = seed_elapsed + (time.time() - start)
            _write_cache_atomic(
                cache_path,
                questions=questions,
                answers=answers,
                contexts=contexts,
                pipeline_time_seconds=pipeline_time,
                complete=True,
                run_metadata=run_metadata,
            )
            logger.info(f"Pipeline done in {pipeline_time:.1f}s (incl. resumed time); cache at {cache_path}")

# --- 评分 ---
    scores: dict = {"pipeline_time_seconds": round(pipeline_time, 1), "num_samples": len(dataset)}
    if not args.skip_ragas:
        start = time.time()
        ragas_per_sample_path = output_path.with_suffix(".ragas.json")
        scores["ragas"] = score_with_ragas(
            questions,
            answers,
            contexts,
            ground_truths,
            evaluator_model=args.ragas_judge_model,
            per_sample_output_path=ragas_per_sample_path,
        )
        scores["ragas_time_seconds"] = round(time.time() - start, 1)
        scores["ragas_judge_model"] = args.ragas_judge_model
        scores["ragas_per_sample_file"] = str(ragas_per_sample_path)
    if not args.skip_deepeval:
        start = time.time()
        deepeval_output_path = output_path.with_suffix(".deepeval.json")
        scores["deepeval"] = score_with_deepeval(
            cache_path=cache_path,
            deepeval_output_path=deepeval_output_path,
            limit=args.limit,
            judge_model=args.deepeval_judge_model,
            concurrency=args.deepeval_concurrency,
        )
        scores["deepeval_time_seconds"] = round(time.time() - start, 1)
        scores["deepeval_judge_model"] = args.deepeval_judge_model

    patronus_pass_labels: list[bool] | None = None
    if not args.skip_patronus:
        start = time.time()
        patronus_output_path = output_path.with_suffix(".patronus.json")
        scores["patronus"] = score_with_patronus(
            cache_path=cache_path,
            patronus_output_path=patronus_output_path,
            limit=args.limit,
            patronus_evaluator=args.patronus_evaluator,
            patronus_criteria=args.patronus_criteria,
        )
        scores["patronus_time_seconds"] = round(time.time() - start, 1)
        scores["patronus_evaluator"] = args.patronus_evaluator
        scores["patronus_criteria"] = args.patronus_criteria
# 若成功提取 pass_rate，则尽力生成正确/错误标签用于诊断。
        if "patronus_fuzzy_match_pass_rate" in scores["patronus"]:
# run_experiment 当前只返回汇总结果；每个样本的标签由 scripts/internal/eval/score_patronus.py 单独记录。
            patronus_pass_labels = None

# --- 本地正确性 LLM judge（替代 Patronus 生成正确/错误标签）---
    correctness_pass_labels: list[bool] | None = None
    if not args.skip_correctness:
        start = time.time()
        correctness_output_path = output_path.with_suffix(".correctness.json")
        correctness_result = score_correctness(
            dataset=dataset,
            answers=answers,
            output_path=correctness_output_path,
            judge_model=args.correctness_judge_model,
        )
        correctness_pass_labels = correctness_result.pop("_pass_labels", None)
        scores["correctness"] = correctness_result
        scores["correctness_time_seconds"] = round(time.time() - start, 1)

    pass_labels = patronus_pass_labels or correctness_pass_labels

# --- 汇总并持久化 ---
    scores["diagnostics"] = build_diagnostics(
        dataset=dataset,
        answers=answers,
        contexts=contexts,
        pass_labels=pass_labels,
    )
    output_path.write_text(json.dumps(scores, indent=2))
    print()
    print("=== FinanceBench Evaluation Results ===")
    print(f"n_samples: {len(dataset)}")
    if "ragas" in scores:
        print("RAGAS:")
        for k, v in scores["ragas"].items():
            print(f"  {k:20s} {v:.4f}")
    if "deepeval" in scores:
        print("DeepEval:")
        for k, v in scores["deepeval"].items():
            if isinstance(v, float):
                print(f"  {k:30s} {v:.4f}")
            elif v is None:
                print(f"  {k:30s} N/A")
            else:
                print(f"  {k:30s} {v}")
    if "patronus" in scores:
        print("Patronus:")
        for k, v in scores["patronus"].items():
            if isinstance(v, float):
                print(f"  {k:40s} {v:.4f}")
            else:
                print(f"  {k:40s} {v}")
    if "correctness" in scores:
        print("Correctness (local LLM judge):")
        for k, v in scores["correctness"].items():
            if isinstance(v, float):
                print(f"  {k:40s} {v:.4f}")
            else:
                print(f"  {k:40s} {v}")
    print(f"\nSaved: {output_path}")

# 费用摘要——只有当前进程设置了 RAG_COST_RUN_ID 时才有意义。
    try:
        from src.services.cost_tracker import CostTracker, _ActiveContext

        run_id, _ = _ActiveContext.get()
        if run_id:
            summary_path = CostTracker.write_run_summary(run_id)
            run_data = CostTracker.summarize(run_id=run_id)["runs"].get(run_id, {})
            if run_data:
                print("\n=== Cost summary ===")
                print(f"  run_id:    {run_id}")
                print(f"  total:     ${run_data['cost_usd']:.4f}  ({run_data['calls']} LLM calls)")
                for model, stats in sorted(
                    run_data["models"].items(), key=lambda kv: -kv[1]["cost_usd"]
                ):
                    print(
                        f"  {model:<32} ${stats['cost_usd']:>9.4f}  "
                        f"in={int(stats['input_tokens']):>9,}  out={int(stats['output_tokens']):>8,}  "
                        f"cache_r={int(stats['cache_read_tokens']):>9,}"
                    )
                if summary_path:
                    print(f"\n  Per-run summary written to: {summary_path}")
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"cost summary failed (non-fatal): {exc}")


if __name__ == "__main__":
    main()
