"""100% Free-Tier Multi-Provider LLM Router with exponential backoff.

Supports:
  1. GEMINI_API_KEY     -> Google GenAI SDK (`google-genai`) + REST fallback
  2. GROQ_API_KEY       -> Groq OpenAI-compatible API (Llama 3.3 70B / Qwen / Llama 8B)
  3. OPENROUTER_API_KEY -> OpenRouter free `:free` model pool

Automatically reads Colab Secrets (`google.colab.userdata`) or environment vars.
"""

from __future__ import annotations

import json
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from core.config import get_secret

LogFn = Callable[[str], None]


@dataclass(frozen=True)
class ProviderTarget:
    provider: str
    model: str


GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
OPENROUTER_MODELS = [
    "google/gemini-2.5-flash-preview:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "qwen/qwen-2.5-coder-32b-instruct:free",
]


def available_providers() -> List[str]:
    providers = []
    if get_secret("GEMINI_API_KEY"):
        providers.append("gemini")
    if get_secret("GROQ_API_KEY"):
        providers.append("groq")
    if get_secret("OPENROUTER_API_KEY"):
        providers.append("openrouter")
    return providers


def strip_code_fences(text: str, expected_lang: str = "") -> str:
    """Extract clean code block from an LLM response."""
    s = text.strip()
    if expected_lang:
        pattern = rf"```{re.escape(expected_lang)}\s*\n(.*?)```"
        m = re.search(pattern, s, flags=re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
    # Generic fenced code block
    m = re.search(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", s, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return s


def _http_post_json(url: str, headers: Dict[str, str], body: Dict, timeout: int = 90) -> Dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:800]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc


def _call_gemini(
    api_key: str,
    model: str,
    prompt: str,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
) -> str:
    # Prefer official `google-genai` SDK if installed
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        client = genai.Client(api_key=api_key)
        cfg_kwargs: Dict = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if system_prompt:
            cfg_kwargs["system_instruction"] = system_prompt
        if json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
        text = getattr(response, "text", None)
        if text:
            return text.strip()
        raise RuntimeError("Gemini SDK returned empty response.")
    except ImportError:
        pass

    # Pure stdlib REST fallback (zero extra dependency failure modes)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload: Dict = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"
    data = _http_post_json(url, {"Content-Type": "application/json"}, payload)
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini REST returned no candidates: {data}")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise RuntimeError("Gemini REST returned empty text.")
    return text


def _call_openai_compat(
    endpoint: str,
    api_key: str,
    model: str,
    prompt: str,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    extra_headers: Optional[Dict[str, str]] = None,
) -> str:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "CloudCreativeStudio/1.0",
    }
    if extra_headers:
        headers.update(extra_headers)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    body: Dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    data = _http_post_json(endpoint, headers, body)
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices returned: {data}")
    content = choices[0].get("message", {}).get("content", "").strip()
    if not content:
        raise RuntimeError("Provider returned empty content.")
    return content


def _is_rate_limit_or_transient(err_text: str) -> bool:
    low = err_text.lower()
    return any(
        token in low
        for token in (
            "429",
            "rate limit",
            "quota",
            "resource_exhausted",
            "too many requests",
            "503",
            "502",
            "500",
            "overloaded",
            "timeout",
            "timed out",
        )
    )


class LLMRouter:
    """Routes prompts across Gemini, Groq, and OpenRouter free tiers with backoff."""

    def __init__(self, preferred_provider: str = "auto") -> None:
        self.preferred_provider = preferred_provider.lower().strip()

    def _build_chain(self) -> List[Tuple[str, str, str]]:
        """Return ordered list of (provider, model, api_key) tuples."""
        gemini_key = get_secret("GEMINI_API_KEY")
        groq_key = get_secret("GROQ_API_KEY")
        or_key = get_secret("OPENROUTER_API_KEY")

        groups: Dict[str, List[Tuple[str, str, str]]] = {
            "gemini": [("gemini", m, gemini_key) for m in GEMINI_MODELS] if gemini_key else [],
            "groq": [("groq", m, groq_key) for m in GROQ_MODELS] if groq_key else [],
            "openrouter": (
                [("openrouter", m, or_key) for m in OPENROUTER_MODELS] if or_key else []
            ),
        }

        order = ["gemini", "groq", "openrouter"]
        if self.preferred_provider in order:
            order.remove(self.preferred_provider)
            order.insert(0, self.preferred_provider)

        chain: List[Tuple[str, str, str]] = []
        for p in order:
            chain.extend(groups[p])
        return chain

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.3,
        max_tokens: int = 4096,
        json_mode: bool = False,
        retries_per_model: int = 2,
        log_callback: Optional[LogFn] = None,
    ) -> str:
        chain = self._build_chain()
        if not chain:
            raise RuntimeError(
                "No LLM API keys configured. Set GEMINI_API_KEY, GROQ_API_KEY, "
                "or OPENROUTER_API_KEY in Colab Secrets or environment variables."
            )

        errors: List[str] = []
        for provider, model, api_key in chain:
            for attempt in range(retries_per_model):
                try:
                    if log_callback:
                        log_callback(f"[llm] Calling {provider}/{model} (attempt {attempt + 1})")
                    if provider == "gemini":
                        return _call_gemini(
                            api_key, model, prompt, system_prompt, temperature, max_tokens, json_mode
                        )
                    if provider == "groq":
                        return _call_openai_compat(
                            "https://api.groq.com/openai/v1/chat/completions",
                            api_key,
                            model,
                            prompt,
                            system_prompt,
                            temperature,
                            max_tokens,
                            json_mode,
                        )
                    return _call_openai_compat(
                        "https://openrouter.ai/api/v1/chat/completions",
                        api_key,
                        model,
                        prompt,
                        system_prompt,
                        temperature,
                        max_tokens,
                        json_mode,
                        extra_headers={
                            "HTTP-Referer": "https://github.com/CloudCreativeStudio",
                            "X-Title": "Cloud Creative Studio",
                        },
                    )
                except Exception as exc:
                    msg = f"{provider}/{model}: {exc}"
                    errors.append(msg)
                    if log_callback:
                        log_callback(f"[llm] Fallback trigger -> {msg[:240]}")
                    if attempt + 1 < retries_per_model and _is_rate_limit_or_transient(str(exc)):
                        delay = (2 ** attempt) * 1.5 + random.uniform(0.2, 0.9)
                        time.sleep(delay)
                        continue
                    break

        raise RuntimeError(
            "All configured free-tier LLM providers failed:\n" + "\n".join(errors[-6:])
        )

    def generate_code(
        self,
        prompt: str,
        system_prompt: str,
        lang: str = "python",
        temperature: float = 0.2,
        max_tokens: int = 6144,
        log_callback: Optional[LogFn] = None,
    ) -> str:
        raw = self.generate_text(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=False,
            log_callback=log_callback,
        )
        return strip_code_fences(raw, expected_lang=lang)

    def generate_json(
        self,
        prompt: str,
        system_prompt: str = "Return ONLY valid JSON with no markdown fences.",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        log_callback: Optional[LogFn] = None,
    ) -> Dict:
        raw = self.generate_text(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            log_callback=log_callback,
        )
        cleaned = strip_code_fences(raw, expected_lang="json")
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Extract first {...} object defensively
            m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if m:
                return json.loads(m.group(0))
            raise
