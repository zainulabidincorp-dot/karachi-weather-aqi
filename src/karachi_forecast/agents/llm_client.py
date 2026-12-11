from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Callable

from karachi_forecast.domain.schemas import AgentCallRecord

logger = logging.getLogger(__name__)


class GroqAgentClient:
    """Thin Groq LLM client with latency tracking, structured call logging, and deterministic fallback."""

    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile", timeout_s: float = 20.0) -> None:
        self.api_key = api_key.strip()
        self.model = model
        self.timeout_s = timeout_s

    def invoke_with_fallback(
        self,
        agent_name: str,
        system_prompt: str,
        user_prompt: str,
        fallback_fn: Callable[[], str],
    ) -> tuple[str, AgentCallRecord]:
        call_id = f"{agent_name}-{uuid.uuid4().hex[:12]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        full_prompt = f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_prompt}"

        if not self.api_key:
            t0 = time.perf_counter()
            fallback_text = fallback_fn()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            record = AgentCallRecord(
                call_id=call_id,
                timestamp_utc=now_iso,
                agent_name=agent_name,
                provider="groq",
                model_id=self.model,
                prompt=full_prompt,
                response=fallback_text,
                latency_ms=latency_ms,
                status="fallback",
                error_message="GROQ_API_KEY not configured; used deterministic fallback.",
            )
            return fallback_text, record

        t0 = time.perf_counter()
        try:
            from groq import Groq

            client = Groq(api_key=self.api_key, timeout=self.timeout_s)
            completion = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                max_tokens=700,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            text = (completion.choices[0].message.content or "").strip()
            if not text:
                raise ValueError("Empty response returned by Groq chat completion.")

            record = AgentCallRecord(
                call_id=call_id,
                timestamp_utc=now_iso,
                agent_name=agent_name,
                provider="groq",
                model_id=self.model,
                prompt=full_prompt,
                response=text,
                latency_ms=latency_ms,
                status="success",
                error_message="",
            )
            return text, record
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.warning("Groq call failed for %s (%s); reverting to fallback.", agent_name, exc)
            fallback_text = fallback_fn()
            record = AgentCallRecord(
                call_id=call_id,
                timestamp_utc=now_iso,
                agent_name=agent_name,
                provider="groq",
                model_id=self.model,
                prompt=full_prompt,
                response=fallback_text,
                latency_ms=latency_ms,
                status="error",
                error_message=str(exc),
            )
            return fallback_text, record
