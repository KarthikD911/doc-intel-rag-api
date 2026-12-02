import json
import logging
import re
from typing import Any, Protocol, TypeVar

import openai
from pydantic import BaseModel

from app.config import settings
from app.errors import LLMResponseError, LLMUnavailableError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMProtocol(Protocol):
    """Minimal interface satisfied by both LLMClient and test FakeLLM."""

    def complete(self, system: str, user: str, json_mode: bool = False) -> str: ...


class LLMClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: int | None = None,
        max_retries: int | None = None,
        json_mode: bool | None = None,
    ) -> None:
        self.api_key = settings.llm_api_key if api_key is None else api_key
        self.base_url = settings.llm_base_url if base_url is None else base_url
        self.model = settings.llm_model if model is None else model
        self.json_mode_enabled = (
            settings.llm_json_mode if json_mode is None else json_mode
        )

        # Pass a placeholder if api_key is blank so app startup does not crash;
        # complete() raises LLMUnavailableError cleanly when called without a key.
        self._client = openai.OpenAI(
            api_key=self.api_key or "not-configured",
            base_url=self.base_url,
            timeout=settings.llm_timeout_s if timeout_s is None else timeout_s,
            max_retries=(
                settings.llm_max_retries if max_retries is None else max_retries
            ),
        )

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        if not self.api_key:
            raise LLMUnavailableError("LLM API key is not configured.")

        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode and self.json_mode_enabled:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self._client.chat.completions.create(**kwargs)
        except openai.BadRequestError as exc:
            # Some providers (e.g. Groq) raise 400 json_validate_failed intermittently
            # in strict json_object mode; retry once without response_format and let
            # parse_json_loose() + Pydantic validate the output.
            if "response_format" in kwargs:
                logger.warning(
                    "JSON mode rejected by provider (%s); retrying without response_format.",
                    exc,
                )
                kwargs.pop("response_format", None)
                try:
                    response = self._client.chat.completions.create(**kwargs)
                except openai.APIError as retry_exc:
                    logger.error(
                        "LLM provider error on retry: %s: %s",
                        type(retry_exc).__name__,
                        retry_exc,
                    )
                    raise LLMUnavailableError(
                        f"LLM service unavailable: {type(retry_exc).__name__}"
                    ) from retry_exc
            else:
                logger.error("LLM provider error: %s: %s", type(exc).__name__, exc)
                raise LLMUnavailableError(
                    f"LLM service unavailable: {type(exc).__name__}"
                ) from exc
        except openai.APIError as exc:
            logger.error("LLM provider error: %s: %s", type(exc).__name__, exc)
            raise LLMUnavailableError(
                f"LLM service unavailable: {type(exc).__name__}"
            ) from exc

        content = response.choices[0].message.content if response.choices else None
        if not content or not content.strip():
            raise LLMResponseError("LLM returned an empty response.")

        return content


def parse_json_loose(raw: str) -> dict[str, Any]:
    """Extract and parse the first JSON object from an LLM reply."""
    text = raw.strip()
    # Strip optional markdown code fences (```json ... ``` or ``` ... ```)
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON object found in LLM response.")

    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON is not a JSON object.")
    return parsed


def complete_json(
    llm: LLMProtocol,
    system: str,
    user: str,
    model_cls: type[T],
    attempts: int = 2,
) -> T:
    """Call the LLM, parse JSON, validate with Pydantic, and retry with error feedback."""
    current_user = user
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        raw = llm.complete(system=system, user=current_user, json_mode=True)
        try:
            data = parse_json_loose(raw)
            return model_cls.model_validate(data)
        except ValueError as exc:
            # In Pydantic v2, ValidationError subclasses ValueError, so this catches
            # both json.JSONDecodeError and schema validation errors together.
            last_error = exc
            err_msg = str(exc)[:300]
            logger.warning(
                "LLM JSON/schema error on attempt %d/%d: %s",
                attempt,
                attempts,
                err_msg,
            )
            current_user = (
                f"{user}\n\n"
                f"Your previous reply was invalid ({err_msg}). "
                f"Return ONLY one valid JSON object."
            )

    raise LLMResponseError(
        f"LLM failed to return valid {model_cls.__name__} after {attempts} attempts: {last_error}"
    )