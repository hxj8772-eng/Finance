"""Cross-encoder 重排服务。

dense + BM25 混合检索先召回较大的候选集；cross-encoder 对 (query, chunk) 成对打分，
再将最相关内容排到前面。项目使用多语言模型 BAAI/bge-reranker-v2-m3，首次运行后
缓存在 Hugging Face 本地目录。模型延迟加载，未使用检索的代码路径无需承担加载开销。

设备默认使用 CPU 以保证长时间评测稳定；可通过 RERANKER_DEVICE 设置 mps、cuda 或 cpu。
支持可选 LoRA adapter：设置 RERANKER_ADAPTER_PATH 后加载微调权重，输入输出接口与基础
CrossEncoder 保持一致，因此无需改变后续 pipeline。
"""

import logging
import os
from functools import lru_cache

logger = logging.getLogger(__name__)

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_DEVICE = "cpu"


class _FtReranker:
    """支持 LoRA adapter 的重排器封装，模拟 `CrossEncoder.predict()` 接口。

    基础 BGE reranker 使用单个 sigmoid 分类头输出 [0,1] 相关性概率；这里对
    (query, chunk) 成对分词并执行前向计算，返回与 pairs 一一对应的分数，
    使调用方无需区分是否加载了微调模型。
    """

    def __init__(self, base_model: str, adapter_path: str, device: str):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.device = torch.device(device)
        logger.info(
            f"Loading FT reranker: base={base_model}, adapter={adapter_path}, device={device}"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        base = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=1)
        self.model = PeftModel.from_pretrained(base, adapter_path).to(self.device)
        self.model.eval()

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 8) -> list[float]:
        """为多组 (query, chunk) 评分，并返回 sigmoid 相关性概率。"""
        torch = self._torch
        scores: list[float] = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            queries = [q for q, _ in batch]
            chunks = [c for _, c in batch]
            enc = self.tokenizer(
                queries, chunks,
                padding=True, truncation=True, max_length=512,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits.squeeze(-1)
                probs = torch.sigmoid(logits)
            scores.extend(probs.float().cpu().tolist())
        return scores


@lru_cache(maxsize=1)
def get_reranker():
    """加载并缓存 cross-encoder；首次调用时会下载模型。

    设置 `RERANKER_ADAPTER_PATH` 时加载 LoRA 微调版本，否则使用原始 BGE-reranker。
    """
    device = os.environ.get("RERANKER_DEVICE", DEFAULT_DEVICE)
    adapter_path = os.environ.get("RERANKER_ADAPTER_PATH", "").strip()
    if adapter_path:
        return _FtReranker(RERANKER_MODEL, adapter_path, device)
    from sentence_transformers import CrossEncoder

    logger.info(f"Loading reranker: {RERANKER_MODEL} on device={device} (stock; first run downloads ~568MB)")
    return CrossEncoder(RERANKER_MODEL, device=device)


def rerank(query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    """按 (query, chunk) 相关性重排，并返回带新分数的 top-k 结果。

    每个结果的 metadata 会增加 rerank_score，同时保留原始检索分数用于诊断。
    同一 query 和 chunk 文本的 cross-encoder 分数是确定性的，因此先查 Redis 缓存；
    只有未命中的 pair 才调用模型计算。
    """
    if not chunks:
        return []

    # 将模型版本纳入缓存 key；切换 LoRA adapter 或基础模型时，会自动让微调前的分数缓存失效。
    adapter_path = os.environ.get("RERANKER_ADAPTER_PATH", "").strip()
    model_id = f"{RERANKER_MODEL}|adapter={adapter_path}" if adapter_path else RERANKER_MODEL

    # 查询每个候选对的缓存，并记录哪些候选仍需执行模型前向计算。
    from src.services.result_cache import _KEY_PREFIX, _client, _hash_key

    cache_prefix = _KEY_PREFIX["reranker"]
    cached_scores: dict[int, float] = {}
    pending_indices: list[int] = []
    pending_pairs: list[tuple[str, str]] = []

    for i, c in enumerate(chunks):
        chunk_text = c.get("content", "")
        key = cache_prefix + _hash_key(model_id, query, chunk_text)
        hit = _client.get(key)
        if isinstance(hit, (int, float)):
            cached_scores[i] = float(hit)
        else:
            pending_indices.append(i)
            pending_pairs.append((query, chunk_text))

    # 仅为未命中的候选计算分数，然后写入缓存。
    if pending_pairs:
        reranker = get_reranker()
        new_scores = reranker.predict(pending_pairs)
        for idx, score in zip(pending_indices, new_scores):
            score_f = float(score)
            cached_scores[idx] = score_f
            chunk_text = chunks[idx].get("content", "")
            key = cache_prefix + _hash_key(model_id, query, chunk_text)
            _client.set(key, score_f)

    scored = [
        {**chunk, "rerank_score": cached_scores[i]}
        for i, chunk in enumerate(chunks)
    ]
    scored.sort(key=lambda c: c["rerank_score"], reverse=True)
    return scored[:top_k]
