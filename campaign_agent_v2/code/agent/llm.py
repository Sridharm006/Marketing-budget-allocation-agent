"""Minimal provider-neutral client (stdlib only) with caching and usage accounting."""
import base64
import hashlib
import json
import mimetypes
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / ".cache"


class LLM:
    def __init__(self):
        self.provider = os.environ.get("LLM_PROVIDER", "anthropic")
        if self.provider not in ("anthropic", "openai"):
            raise SystemExit("LLM_PROVIDER must be 'anthropic' or 'openai' (any OpenAI-compatible service)")
        key = "ANTHROPIC_API_KEY" if self.provider == "anthropic" else "OPENAI_API_KEY"
        self.key = os.environ.get(key)
        self.model = os.environ.get("LLM_MODEL")
        if not self.key or not self.model:
            raise SystemExit(f"Set {key} and LLM_MODEL (see code/README.md), or pass --offline.")
        default = "https://api.anthropic.com/v1" if self.provider == "anthropic" else "https://api.openai.com/v1"
        self.base = os.environ.get("LLM_BASE_URL", default).rstrip("/")
        self.calls = []
        self._lock = threading.Lock()

    def _post(self, url, headers, body):
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json", **headers})
                with urllib.request.urlopen(req, timeout=240) as resp:
                    return json.load(resp)
            except urllib.error.HTTPError as e:
                if e.code not in (408, 409, 429, 500, 502, 503, 529) or attempt == 5:
                    raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:400]}") from None
            except (urllib.error.URLError, TimeoutError):
                if attempt == 5:
                    raise
            time.sleep(min(60, 2 ** (attempt + 1)))

    def json(self, system, text, images=(), stage="", case_id="", max_tokens=4000):
        """Ask for one JSON object. images is a list of (label, path)."""
        blobs = [(label, Path(p).read_bytes(), mimetypes.guess_type(str(p))[0] or "image/jpeg") for label, p in images]
        digest = hashlib.sha256(json.dumps([self.provider, self.model, system, text, max_tokens,
                                            [(l, hashlib.sha256(b).hexdigest()) for l, b, _ in blobs]]).encode()).hexdigest()
        cached = CACHE / f"{digest}.json"
        if cached.exists():
            hit = json.loads(cached.read_text())
            self._record(stage, case_id, hit["usage"], True)
            return hit["data"]
        usage = {"input_tokens": 0, "output_tokens": 0}
        prompt = text
        for _ in range(3):
            reply, used = self._complete(system, prompt, blobs, max_tokens)
            usage = {k: usage[k] + used[k] for k in usage}
            try:
                data = parse_json(reply)
                break
            except ValueError:
                prompt = text + "\n\nYour previous reply was not one valid JSON object. Reply with JSON only, and be concise."
        else:
            self._record(stage, case_id, usage, False)
            raise RuntimeError("model did not return valid JSON")
        CACHE.mkdir(exist_ok=True)
        cached.write_text(json.dumps({"data": data, "usage": usage}))
        self._record(stage, case_id, usage, False)
        return data

    def _record(self, stage, case_id, usage, cached):
        with self._lock:
            self.calls.append({"provider": self.provider, "model": self.model, "stage": stage,
                               "case_id": case_id, "cached": cached, **usage})

    def _complete(self, system, text, blobs, max_tokens):
        content = []
        for label, raw, mime in blobs:
            data = base64.b64encode(raw).decode()
            content.append({"type": "text", "text": label})
            if self.provider == "anthropic":
                content.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}})
            else:
                content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
        content.append({"type": "text", "text": text})
        if self.provider == "anthropic":
            r = self._post(self.base + "/messages", {"x-api-key": self.key, "anthropic-version": "2023-06-01"},
                           {"model": self.model, "max_tokens": max_tokens, "system": system,
                            "messages": [{"role": "user", "content": content}]})
            u = r.get("usage", {})
            total_in = sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            return "".join(b.get("text", "") for b in r["content"]), {"input_tokens": total_in, "output_tokens": u.get("output_tokens", 0)}
        body = {"model": self.model, os.environ.get("LLM_MAX_TOKENS_FIELD", "max_tokens"): max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        r = self._post(self.base + "/chat/completions", {"authorization": f"Bearer {self.key}"}, body)
        u = r.get("usage", {})
        return r["choices"][0]["message"]["content"] or "", {"input_tokens": u.get("prompt_tokens", 0),
                                                            "output_tokens": u.get("completion_tokens", 0)}


def parse_json(text):
    start = text.find("{")
    if start < 0:
        raise ValueError("no object")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    return value
