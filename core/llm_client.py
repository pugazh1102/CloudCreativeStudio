"""100% Free-Tier Multi-Provider LLM Router with Auto-Discovery & Fallback.

Updated for current late-2026 free-tier model pools:
  1. GEMINI_API_KEY     -> Google GenAI SDK (`google-genai`) + REST fallback
     (`gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`, plus live
     `/v1beta/models` auto-discovery when a model ID retires or 404s)
  2. GROQ_API_KEY       -> Groq OpenAI-compatible API
     (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, plus live
     `/openai/v1/models` fallback)
  3. OPENROUTER_API_KEY -> OpenRouter Free Models Router & `:free` pool
     (`openrouter/free`, `nvidia/nemotron-3-ultra-550b-a55b:free`,
     `nvidia/nemotron-3.5-lightning:free`, `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`,
     `google/gemma-4-31b-it:free`, `poolside/laguna-xs-2.1:free`, `recursive/flint-v1.1:free`,
     plus live `:free` discovery from `/api/v1/models`)
  4. HF_TOKEN (optional)-> HuggingFace Inference Router (`https://router.huggingface.co/v1`)

Environment overrides (optional):
  - `CCS_GEMINI_MODEL`
  - `CCS_GROQ_MODEL`
  - `CCS_OPENROUTER_MODEL`

Automatically reads Colab Secrets (`google.colab.userdata`) or environment vars.
"""

from __future__ import annotations

import json
import os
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


# Current verified free-tier model pools (December 2026)
GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
]

GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]

OPENROUTER_MODELS = [
    "openrouter/free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "google/gemma-4-31b-it:free",
    "poolside/laguna-xs-2.1:free",
    "recursive/flint-v1.1:free",
]

HF_MODELS = [
    "Qwen/Qwen2.5-Coder-32B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct",
]

# In-memory cache of live-discovered models per provider for the current process
_DISCOVERED_MODELS_CACHE: Dict[str, List[str]] = {}


def available_providers() -> List[str]:
    providers = []
    if get_secret("GEMINI_API_KEY"):
        providers.append("gemini")
    if get_secret("GROQ_API_KEY"):
        providers.append("groq")
    if get_secret("OPENROUTER_API_KEY"):
        providers.append("openrouter")
    if get_secret("HF_TOKEN"):
        providers.append("huggingface")
    return providers


def strip_code_fences(text: str, expected_lang: str = "") -> str:
    """Extract clean code block from an LLM response."""
    s = text.strip()
    if expected_lang:
        pattern = rf"```{re.escape(expected_lang)}\s*\n(.*?)```"
        m = re.search(pattern, s, flags=re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
    m = re.search(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", s, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    return s


def _http_get_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 20) -> Dict:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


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


def _is_gemini_v3_or_newer(model: str) -> bool:
    """Gemini 3.5+ / 3.6 / 3.8 / 4.x deprecate temperature, top_p, and top_k."""
    low = model.lower()
    return bool(re.match(r"^(?:models/)?gemini-(?:[3-9]|\d{2,})", low))


def _dedupe(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        clean = item.strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _discover_gemini_models(api_key: str) -> List[str]:
    """Live-discover active text-generation Gemini models for this API key."""
    if "gemini" in _DISCOVERED_MODELS_CACHE:
        return _DISCOVERED_MODELS_CACHE["gemini"]
    discovered: List[str] = []
    try:
        data = _http_get_json(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}")
        skip_tokens = ("tts", "image", "embedding", "whisper", "veo", "imagen", "audio", "live", "aqa")
        for m in data.get("models", []) or []:
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            name = str(m.get("name", "")).replace("models/", "").strip()
            low = name.lower()
            if not low.startswith("gemini-"):
                continue
            if any(tok in low for tok in skip_tokens):
                continue
            if "flash" in low or "lite" in low:
                discovered.append(name)
        # Prefer newer version numbers first
        discovered.sort(reverse=True)
    except Exception:
        pass
    _DISCOVERED_MODELS_CACHE["gemini"] = discovered[:6]
    return _DISCOVERED_MODELS_CACHE["gemini"]


def _discover_groq_models(api_key: str) -> List[str]:
    """Live-discover active Groq chat models for this API key."""
    if "groq" in _DISCOVERED_MODELS_CACHE:
        return _DISCOVERED_MODELS_CACHE["groq"]
    discovered: List[str] = []
    try:
        data = _http_get_json(
            "https://api.groq.com/openai/v1/models",
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "CloudCreativeStudio/1.0",
            },
        )
        skip_tokens = ("whisper", "guard", "tts", "embed", "audio", "safeguard", "playai")
        for m in data.get("data", []) or []:
            mid = str(m.get("id", "")).strip()
            low = mid.lower()
            if not mid or any(tok in low for tok in skip_tokens):
                continue
            discovered.append(mid)
    except Exception:
        pass
    _DISCOVERED_MODELS_CACHE["groq"] = discovered[:6]
    return _DISCOVERED_MODELS_CACHE["groq"]


def _discover_openrouter_free_models(api_key: str) -> List[str]:
    """Live-discover zero-cost text models currently active on OpenRouter."""
    if "openrouter" in _DISCOVERED_MODELS_CACHE:
        return _DISCOVERED_MODELS_CACHE["openrouter"]
    discovered: List[str] = []
    try:
        data = _http_get_json(
            "https://openrouter.ai/api/v1/models",
            headers={
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "CloudCreativeStudio/1.0",
            },
        )
        skip_tokens = ("embed", "rerank", "tts", "stt", "voice", "audio", "whisper", "transcribe", "lyria")
        for m in data.get("data", []) or []:
            mid = str(m.get("id", "")).strip()
            low = mid.lower()
            if not mid or any(tok in low for tok in skip_tokens):
                continue
            pricing = m.get("pricing") or {}
            is_free_price = str(pricing.get("prompt", "1")) == "0" and str(pricing.get("completion", "1")) == "0"
            if mid.endswith(":free") or (is_free_price and mid != "openrouter/free"):
                discovered.append(mid)
    except Exception:
        pass
    _DISCOVERED_MODELS_CACHE["openrouter"] = discovered[:8]
    return _DISCOVERED_MODELS_CACHE["openrouter"]


def _call_gemini(
    api_key: str,
    model: str,
    prompt: str,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
) -> str:
    send_temp = not _is_gemini_v3_or_newer(model)

    # Prefer official `google-genai` SDK if installed
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        client = genai.Client(api_key=api_key)
        cfg_kwargs: Dict = {
            "max_output_tokens": max_tokens,
        }
        if send_temp:
            cfg_kwargs["temperature"] = temperature
        if system_prompt:
            cfg_kwargs["system_instruction"] = system_prompt
        if json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"

        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
        except Exception as exc:
            # Retry once without temperature if rejected by a newer model variant
            if "temperature" in str(exc).lower() and "temperature" in cfg_kwargs:
                cfg_kwargs.pop("temperature", None)
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
            else:
                raise

        text = getattr(response, "text", None)
        if text:
            return text.strip()
        raise RuntimeError("Gemini SDK returned empty response.")
    except ImportError:
        pass

    # Pure stdlib REST fallback (zero extra dependency failure modes)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    gen_cfg: Dict = {"maxOutputTokens": max_tokens}
    if send_temp:
        gen_cfg["temperature"] = temperature
    if json_mode:
        gen_cfg["responseMimeType"] = "application/json"

    payload: Dict = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": gen_cfg,
    }
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

    try:
        data = _http_post_json(url, {"Content-Type": "application/json"}, payload)
    except RuntimeError as exc:
        if "temperature" in str(exc).lower() and "temperature" in gen_cfg:
            gen_cfg.pop("temperature", None)
            data = _http_post_json(url, {"Content-Type": "application/json"}, payload)
        else:
            raise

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

    try:
        data = _http_post_json(endpoint, headers, body)
    except RuntimeError as exc:
        # Some free-tier models reject `response_format` or `temperature`
        low = str(exc).lower()
        if "400" in low and ("response_format" in low or "json_object" in low) and "response_format" in body:
            body.pop("response_format", None)
            data = _http_post_json(endpoint, headers, body)
        elif "400" in low and "temperature" in low and "temperature" in body:
            body.pop("temperature", None)
            data = _http_post_json(endpoint, headers, body)
        else:
            raise

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices returned: {data}")
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, list):
        content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    content = str(content or "").strip()
    if not content:
        raise RuntimeError("Provider returned empty content.")
    return content


def _is_model_unavailable(err_text: str) -> bool:
    """Detect retired/missing models so we fail over immediately without sleeping."""
    low = err_text.lower()
    return any(
        token in low
        for token in (
            "404",
            "not_found",
            "not found",
            "no longer available",
            "decommissioned",
            "deprecated",
            "does not exist",
            "invalid model",
            "model_not_found",
        )
    )


def _is_rate_limit_or_transient(err_text: str) -> bool:
    if _is_model_unavailable(err_text):
        return False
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
    """Routes prompts across Gemini, Groq, OpenRouter, and HF free tiers with live fallback."""

    def __init__(self, preferred_provider: str = "auto") -> None:
        self.preferred_provider = preferred_provider.lower().strip()

    def _provider_models(self, provider: str) -> List[str]:
        if provider == "gemini":
            override = os.environ.get("CCS_GEMINI_MODEL", "").strip()
            return _dedupe(([override] if override else []) + GEMINI_MODELS)
        if provider == "groq":
            override = os.environ.get("CCS_GROQ_MODEL", "").strip()
            return _dedupe(([override] if override else []) + GROQ_MODELS)
        if provider == "openrouter":
            override = os.environ.get("CCS_OPENROUTER_MODEL", "").strip()
            return _dedupe(([override] if override else []) + OPENROUTER_MODELS)
        if provider == "huggingface":
            return list(HF_MODELS)
        return []

    def _build_chain(self) -> List[Tuple[str, str, str]]:
        """Return ordered list of (provider, model, api_key) tuples."""
        keys = {
            "gemini": get_secret("GEMINI_API_KEY"),
            "groq": get_secret("GROQ_API_KEY"),
            "openrouter": get_secret("OPENROUTER_API_KEY"),
            "huggingface": get_secret("HF_TOKEN"),
        }
        order = ["gemini", "groq", "openrouter", "huggingface"]
        if self.preferred_provider in order:
            order.remove(self.preferred_provider)
            order.insert(0, self.preferred_provider)

        chain: List[Tuple[str, str, str]] = []
        for provider in order:
            api_key = keys.get(provider, "")
            if not api_key:
                continue
            for model in self._provider_models(provider):
                chain.append((provider, model, api_key))
        return chain

    def _discover_extra_models(self, provider: str, api_key: str, already_tried: set) -> List[Tuple[str, str, str]]:
        if provider == "gemini":
            found = _discover_gemini_models(api_key)
        elif provider == "groq":
            found = _discover_groq_models(api_key)
        elif provider == "openrouter":
            found = _discover_openrouter_free_models(api_key)
        else:
            found = []
        return [(provider, m, api_key) for m in found if (provider, m) not in already_tried]

    def _invoke(
        self,
        provider: str,
        model: str,
        api_key: str,
        prompt: str,
        system_prompt: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> str:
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
        if provider == "huggingface":
            return _call_openai_compat(
                "https://router.huggingface.co/v1/chat/completions",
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
                "HTTP-Referer": "https://github.com/pugazh1102/CloudCreativeStudio",
                "X-Title": "Cloud Creative Studio",
            },
        )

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
        queue_chain = list(self._build_chain())
        if not queue_chain:
            raise RuntimeError(
                "No LLM API keys configured. Set GEMINI_API_KEY, GROQ_API_KEY, "
                "OPENROUTER_API_KEY, or HF_TOKEN in Colab Secrets or environment variables."
            )

        errors: List[str] = []
        tried: set = set()
        discovery_done: set = set()
        idx = 0

        while idx < len(queue_chain):
            provider, model, api_key = queue_chain[idx]
            idx += 1
            if (provider, model) in tried:
                continue
            tried.add((provider, model))

            for attempt in range(retries_per_model):
                try:
                    if log_callback:
                        log_callback(f"[llm] Calling {provider}/{model} (attempt {attempt + 1})")
                    return self._invoke(
                        provider, model, api_key, prompt, system_prompt, temperature, max_tokens, json_mode
                    )
                except Exception as exc:
                    err_str = str(exc)
                    msg = f"{provider}/{model}: {err_str}"
                    errors.append(msg)
                    if log_callback:
                        log_callback(f"[llm] Fallback trigger -> {msg[:240]}")

                    # If static model IDs 404 or are retired, trigger live discovery for this provider once
                    if _is_model_unavailable(err_str) and provider not in discovery_done:
                        discovery_done.add(provider)
                        extras = self._discover_extra_models(provider, api_key, tried)
                        if extras:
                            if log_callback:
                                names = ", ".join(m for _, m, _ in extras)
                                log_callback(f"[llm] Discovered live {provider} models: {names}")
                            queue_chain.extend(extras)
                        break

                    if attempt + 1 < retries_per_model and _is_rate_limit_or_transient(err_str):
                        delay = (2 ** attempt) * 1.5 + random.uniform(0.2, 0.9)
                        time.sleep(delay)
                        continue
                    break

        raise RuntimeError(
            "All configured free-tier LLM providers failed:\n" + "\n".join(errors[-10:])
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
            m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if m:
                return json.loads(m.group(0))
            raise
