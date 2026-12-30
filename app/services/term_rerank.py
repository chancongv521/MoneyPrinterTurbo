"""可选的搜索关键词重排：调用一个 rerank 接口，把更贴近主题的关键词提前。

与 TwelveLabs 的 embed 重排不同，这里直接使用 rerank 模型给出的
``relevance_score``。部分自建网关把 rerank 模型挂在独立路径下（例如
``.../v1/raw/others/<model>``），请求体沿用常见的 ``query`` + ``documents``
格式，响应读取 ``results[].index`` 与 ``relevance_score``。

未配置接口地址时所有函数都是无副作用的 no-op，保持原有关键词顺序。
任何失败都退回原顺序，不影响主流程。
"""

from __future__ import annotations

from typing import Any

import requests
from loguru import logger

from app.config import config
from app.utils.request_logging import trace_http_call


DEFAULT_TIMEOUT_SECONDS = 30


def _setting(key: str, default: Any = "") -> Any:
    value = config.app.get(key, default)
    return value


def rerank_url() -> str:
    return str(_setting("term_rerank_url", "") or "").strip()


def rerank_api_key() -> str:
    key = str(_setting("term_rerank_api_key", "") or "").strip()
    if key:
        return key
    # 复用已有 LLM Provider 的 Key：薄网关常把 rerank 和文本模型放在一起。
    provider = str(config.app.get("llm_provider", "") or "").strip().lower()
    if provider:
        return str(config.app.get(f"{provider}_api_key", "") or "").strip()
    return ""


def is_enabled() -> bool:
    return bool(rerank_url())


def _timeout() -> float:
    raw = _setting("term_rerank_timeout_seconds", DEFAULT_TIMEOUT_SECONDS)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_SECONDS
    if not (0 < value <= 300):
        return DEFAULT_TIMEOUT_SECONDS
    return value


def _parse_results(payload: Any) -> list[tuple[int, float]]:
    if not isinstance(payload, dict):
        raise ValueError("rerank response must be a JSON object")
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("rerank response has no results list")
    parsed: list[tuple[int, float]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        score = item.get("relevance_score")
        if isinstance(index, bool) or not isinstance(index, int):
            continue
        if not isinstance(score, (int, float)) or isinstance(score, bool):
            continue
        parsed.append((index, float(score)))
    return parsed


def rerank_terms(subject: str, terms: list[str]) -> list[str]:
    """按与主题的相关度重排关键词，失败时返回原顺序。"""
    if not is_enabled() or not subject or len(terms) < 2:
        return terms
    url = rerank_url()
    body = {"query": subject, "documents": list(terms), "top_n": len(terms)}
    headers = {"Content-Type": "application/json"}
    api_key = rerank_api_key()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        response = trace_http_call(
            "POST", requests.post, url,
            json=body, headers=headers, timeout=_timeout(),
        )
        response.raise_for_status()
        parsed = _parse_results(response.json())
    except Exception as exc:  # noqa: BLE001 - rerank is best effort
        logger.warning(f"term rerank failed, keeping original order: {exc}")
        return terms

    if len(parsed) != len(terms):
        logger.warning(
            "term rerank returned an incomplete ranking, keeping original order"
        )
        return terms
    seen = set()
    ranked: list[str] = []
    for index, _score in sorted(parsed, key=lambda pair: pair[1], reverse=True):
        if index < 0 or index >= len(terms) or index in seen:
            logger.warning(
                "term rerank returned an out-of-range index, keeping original order"
            )
            return terms
        seen.add(index)
        ranked.append(terms[index])
    if len(ranked) != len(terms):
        return terms
    logger.info(f"term rerank reordered {len(ranked)} search terms for '{subject}'")
    return ranked
