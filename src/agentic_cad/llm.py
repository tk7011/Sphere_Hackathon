"""OpenAI-compatible client for the self-hosted vLLM: text and images in, text or JSON out."""
import base64
import contextvars
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from openai import OpenAI
from PIL import Image

from . import config

_client = None

# Agent logs: every model call is appended to <part dir>/agents.jsonl (who asked, what, what came back, how long).
# The pipeline sets CASE_DIR per part; calls outside a part go to WORK_DIR/agents.jsonl. AGENT_LOG=0 turns it off.
CASE_DIR: contextvars.ContextVar = contextvars.ContextVar("case_dir", default=None)
_LOG_LOCK = threading.Lock()


def _agent() -> str:
    """Name of the module that called into llm.py: planner, coder, eyes, eyes_grid, ..."""
    f = sys._getframe(1)
    while f is not None and f.f_globals.get("__name__", "").endswith("llm"):
        f = f.f_back
    return f.f_globals.get("__name__", "?").rsplit(".", 1)[-1] if f is not None else "?"


def _record(**event) -> None:
    if not config.AGENT_LOG:
        return
    try:
        folder = CASE_DIR.get() or config.WORK_DIR
        folder.mkdir(parents=True, exist_ok=True)
        system = event.pop("system", "")
        key = hashlib.sha1(system.encode()).hexdigest()[:10]
        prompts = config.WORK_DIR / "prompts"
        prompts.mkdir(parents=True, exist_ok=True)
        if not (prompts / f"{key}.md").exists():  # system prompts are long and repeat: stored once, referenced by key
            (prompts / f"{key}.md").write_text(system, encoding="utf-8")
        line = json.dumps({"system": key, **event}, default=str)
        with _LOG_LOCK, open(folder / "agents.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:  # logging must never cost a part
        pass


def available() -> bool:
    return bool(os.environ.get("OPENAI_BASE_URL") and config.OPENAI_MODEL)


def image(src: Path | Image.Image, max_px: int = config.IMAGE_PX) -> dict:
    img = (src if isinstance(src, Image.Image) else Image.open(src)).convert("RGB")
    img.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return {"type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}


def chat(system: str, parts: list, *, timeout: float, temperature: float = 0.2, thinking: bool = False) -> str:
    """`parts` is a list of strings and image() parts, sent as one user message."""
    global _client
    # no SDK retry: a timed-out call retried would overrun the part deadline
    _client = _client or OpenAI(api_key=os.environ.get("OPENAI_API_KEY") or "EMPTY", max_retries=0)
    content = [{"type": "text", "text": p} if isinstance(p, str) else p for p in parts]
    agent, t0 = _agent(), time.monotonic()
    texts = [p if isinstance(p, str) else "<image>" for p in parts]
    try:
        reply = _client.chat.completions.create(
        model=config.OPENAI_MODEL, temperature=temperature, timeout=max(1.0, min(timeout, config.LLM_TIMEOUT_S)),
        max_tokens=config.MAX_TOKENS,
        # Qwen3-style thinking writes thousands of tokens before the answer; vLLM ignores the flag for other models
        extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
        )
    except Exception as exc:
        _record(agent=agent, ok=False, seconds=round(time.monotonic() - t0, 1), error=f"{type(exc).__name__}: {exc}",
                temperature=temperature, thinking=thinking, images=texts.count("<image>"), system=system,
                prompt=[t for t in texts if t != "<image>"])
        raise
    choice = reply.choices[0]
    reasoning = getattr(choice.message, "reasoning_content", None) or getattr(choice.message, "reasoning", None) or ""
    text = re.sub(r"<think>.*?</think>", "", choice.message.content or "", flags=re.S).strip()
    if not text and not thinking:  # some reasoning parsers file a no-thinking answer under reasoning
        text = reasoning.strip()
    usage = getattr(reply, "usage", None)
    _record(agent=agent, ok=bool(text), seconds=round(time.monotonic() - t0, 1), finish_reason=choice.finish_reason,
            prompt_tokens=getattr(usage, "prompt_tokens", None), completion_tokens=getattr(usage, "completion_tokens", None),
            temperature=temperature, thinking=thinking, images=texts.count("<image>"), system=system,
            prompt=[t for t in texts if t != "<image>"], reply=text, reasoning_chars=len(reasoning))
    if not text:  # typically thinking used up MAX_TOKENS before the answer started
        raise ValueError(f"empty reply (finish_reason={choice.finish_reason}, {len(reasoning)} chars of reasoning)")
    return text


def _parse(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("no JSON object in the reply")
    return json.loads(match.group())


def chat_json(system: str, parts: list, *, timeout: float) -> dict:
    text = chat(system, parts, timeout=timeout)
    try:
        return _parse(text)
    except ValueError:  # one repair retry
        _record(agent=_agent(), ok=False, event="json_parse_failed", system="", reply_head=text[:300])
        try:
            return _parse(chat("Return only the corrected, valid JSON object. No prose.", [text], timeout=timeout))
        except ValueError:
            raise ValueError(f"no valid JSON object in the reply, which began: {text[:300]!r}") from None
