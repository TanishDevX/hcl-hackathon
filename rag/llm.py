"""LangChain Qwen3 chat client (plain-text with [n] citations, NO JSON)."""

from __future__ import annotations

import logging
import re
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

import config

logger = logging.getLogger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


def llm_configured() -> bool:
    """Return True when either local Ollama or hosted Qwen3 API credentials are configured."""
    return bool(config.OLLAMA_MODEL or (config.LLM_API_KEY and config.LLM_MODEL))


def strip_thinking(text: str) -> str:
    """Remove Qwen3 <think>...</think> reasoning blocks if present."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _THINK_OPEN_RE.sub("", cleaned)
    return cleaned.strip()


def complete_text(
    system: str,
    user: str,
    timeout_s: int = config.LLM_TIMEOUT_S,
) -> Optional[str]:
    """Call Qwen3 via LangChain (ChatOllama or ChatOpenAI) and return plain text.

    Returns None on missing config, network/provider error, or timeout.
    """
    if not llm_configured():
        return None

    try:
        if config.OLLAMA_MODEL:
            from langchain_ollama import ChatOllama

            llm = ChatOllama(
                model=config.OLLAMA_MODEL,
                temperature=0,
            )
        else:
            llm = ChatOpenAI(
                model=config.LLM_MODEL,
                api_key=config.LLM_API_KEY,
                base_url=config.LLM_BASE_URL,
                temperature=0,
                timeout=timeout_s,
                max_retries=1,
            )

        msg = llm.invoke(
            [
                SystemMessage(content=system),
                HumanMessage(content=user),
            ]
        )
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        return strip_thinking(content)
    except Exception as exc:
        logger.warning("LLM complete_text failed (%s): %s", type(exc).__name__, exc)
        return None
