"""OpenAI-compatible client for the self-hosted vLLM: text and images in, text or JSON out."""
import base64
import io
import json
import os
import re
from pathlib import Path

from openai import OpenAI
from PIL import Image

from . import config

_client = None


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
    reply = _client.chat.completions.create(
        model=config.OPENAI_MODEL, temperature=temperature, timeout=max(1.0, min(timeout, config.LLM_TIMEOUT_S)),
        max_tokens=config.MAX_TOKENS,
        # Qwen3-style thinking writes thousands of tokens before the answer; vLLM ignores the flag for other models
        extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
    )
    choice = reply.choices[0]
    reasoning = getattr(choice.message, "reasoning_content", None) or getattr(choice.message, "reasoning", None) or ""
    text = re.sub(r"<think>.*?</think>", "", choice.message.content or "", flags=re.S).strip()
    if not text and not thinking:  # some reasoning parsers file a no-thinking answer under reasoning
        text = reasoning.strip()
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
        try:
            return _parse(chat("Return only the corrected, valid JSON object. No prose.", [text], timeout=timeout))
        except ValueError:
            raise ValueError(f"no valid JSON object in the reply, which began: {text[:300]!r}") from None
