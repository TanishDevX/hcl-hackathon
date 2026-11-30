"""The only file that needs a key: gpt-oss on Groq, JSON output validated with pydantic."""
from __future__ import annotations

import json

import groq
from pydantic import BaseModel, Field, ValidationError, field_validator

from report_comparator import config


class LLMUnavailable(RuntimeError):
    """No key, network/API failure, or unusable output. Callers must not treat this as 'not found'."""


class Citation(BaseModel):
    source: int
    quote: str


class Answer(BaseModel):
    found: bool
    answer: str = ""
    citations: list[Citation] = Field(default_factory=list)

    @field_validator("answer", mode="before")
    @classmethod
    def _none_to_empty(cls, v):
        return v or ""

    @field_validator("citations", mode="before")
    @classmethod
    def _none_to_list(cls, v):
        return v or []


class Scope(BaseModel):
    in_scope: bool
    about_tool: bool = False
    search_terms: str = ""
    reason: str = ""

    @field_validator("search_terms", "reason", mode="before")
    @classmethod
    def _none_to_empty(cls, v):
        if isinstance(v, list):
            return " ".join(map(str, v))
        return v or ""


class Metric(BaseModel):
    found: bool
    value: str = ""
    unit: str = ""
    period: str = ""
    basis: str = "unspecified"
    definition: str = ""
    source: int = 0
    quote: str = ""

    @field_validator("value", "unit", "period", "basis", "definition", "quote", mode="before")
    @classmethod
    def _to_text(cls, v):
        return "" if v is None else str(v)

    @field_validator("source", mode="before")
    @classmethod
    def _no_source(cls, v):
        return 0 if v is None else v


def configured() -> bool:
    return bool(config.GROQ_API_KEY)


def _create(model: str, retries: int, system: str, user: str, max_tokens: int) -> str:
    client = groq.Groq(api_key=config.GROQ_API_KEY, timeout=config.LLM_TIMEOUT, max_retries=retries)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_object"},
        temperature=0,
        reasoning_effort="low",
        max_completion_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""


def complete(system: str, user: str, schema: type[BaseModel], max_tokens: int = config.LLM_MAX_TOKENS,
             models: tuple[str, ...] = ()) -> BaseModel:
    """Tries each model in turn: a rate-limited one is skipped at once, the last one is waited for."""
    if not configured():
        raise LLMUnavailable("GROQ_API_KEY is not set (copy .env.example to .env and add the key)")
    models = tuple(dict.fromkeys(models or (config.GROQ_MODEL, config.GROQ_SMALL_MODEL)))
    for position, model in enumerate(models, start=1):
        last = position == len(models)
        try:
            content = _create(model, config.LLM_MAX_RETRIES if last else 0, system, user, max_tokens)
            return schema.model_validate(json.loads(content))
        except groq.RateLimitError as err:
            if last:
                raise LLMUnavailable("Groq rate limit reached. Wait about a minute and ask again.") from err
        except (json.JSONDecodeError, ValidationError) as err:
            raise LLMUnavailable(f"the model returned unusable JSON ({type(err).__name__})") from err
        except Exception as err:    # network, auth, bad model id
            raise LLMUnavailable(f"Groq call failed: {type(err).__name__}: {str(err)[:200]}") from err


def scope_json(system: str, user: str) -> Scope:
    return complete(system, user, Scope, max_tokens=500, models=(config.GROQ_SMALL_MODEL, config.GROQ_MODEL))


def answer_json(system: str, user: str) -> Answer:
    return complete(system, user, Answer)


def metric_json(system: str, user: str) -> Metric:
    return complete(system, user, Metric, models=(config.GROQ_MODEL,))
