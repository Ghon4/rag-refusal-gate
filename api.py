"""Embedding and chat calls to the Gemini API, one small wrapper.

The probe needs two calls, so this is plain urllib from the standard library
rather than an SDK. Rate limits and 5xx replies are waited out; a bad key or a
bad request fails at once. No error message ever contains the key.
"""

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"

# Texts per embeddings request. Small calls are friendlier to the free tier.
BATCH_SIZE = 20
# A rate-limited call is waited out for this long in total before giving up.
PATIENCE_SECONDS = 600.0


class ApiError(RuntimeError):
    """A call failed for a reason retrying will not fix."""


def load_env(path=".env"):
    """Read KEY=VALUE lines into the environment. A value already set wins."""
    file = Path(path)
    if not file.exists():
        return
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


def settings():
    return {
        "key": os.environ.get("LLM_API_KEY", "").strip(),
        "base_url": (os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL).rstrip("/"),
        "model": os.environ.get("LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        "embedding_model": os.environ.get("LLM_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip() or DEFAULT_EMBEDDING_MODEL,
        "timeout": float(os.environ.get("LLM_TIMEOUT_SECONDS", "20") or 20),
    }


def _retry_after(error):
    value = error.headers.get("Retry-After") if error.headers else None
    if not value:
        return None
    try:
        return max(float(value), 0.0)
    except ValueError:
        return None


def _detail(body):
    """The provider's message, shortened. It never holds the key."""
    text = body.decode("utf-8", "replace")
    try:
        message = json.loads(text)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        message = text
    return " ".join(str(message).split())[:200]


def post(conf, path, payload):
    """Send one request and return the parsed reply, waiting out 429 and 5xx."""
    if not conf["key"]:
        raise ApiError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")

    url = f"{conf['base_url']}{path}"
    body = json.dumps(payload).encode("utf-8")
    headers = {"Authorization": f"Bearer {conf['key']}", "Content-Type": "application/json"}
    deadline = time.monotonic() + PATIENCE_SECONDS
    attempt = 0

    while True:
        attempt += 1
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=conf["timeout"]) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            status = error.code
            detail = _detail(error.read()[:800])
            wait = _retry_after(error)
            error.close()
            if status == 429:
                wait = wait if wait is not None else min(2.0 * attempt, 60.0)
            elif status >= 500:
                wait = wait if wait is not None else min(2.0 ** attempt, 30.0)
            else:
                raise ApiError(f"{path} answered {status}: {detail}") from None
            print(f"    {path} answered {status}, waiting {wait:.0f}s")
        except (urllib.error.URLError, TimeoutError) as error:
            wait = min(2.0 ** attempt, 30.0)
            print(f"    {path} failed ({error}), waiting {wait:.0f}s")
            if attempt >= 6:
                raise ApiError(f"{path} failed after {attempt} tries: {error}") from None
        except ValueError as error:
            raise ApiError(f"{path} returned something that is not JSON: {error}") from None

        if time.monotonic() + wait >= deadline:
            raise ApiError(f"{path} kept failing; gave up after {attempt} tries.")
        time.sleep(wait)


def embed(conf, texts, pause=1.0):
    """One vector per text, in the same order, in batches of BATCH_SIZE."""
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        if start and pause:
            time.sleep(pause)
        reply = post(conf, "/embeddings", {"model": conf["embedding_model"], "input": batch})
        items = reply.get("data") or []
        if len(items) != len(batch):
            raise ApiError(f"embedding reply had {len(items)} vectors for {len(batch)} texts")
        order = sorted(range(len(items)), key=lambda i: items[i].get("index", i))
        vectors.extend(items[i]["embedding"] for i in order)
    return vectors


def complete(conf, prompt):
    """The model's reply to one user message, with sampling pinned."""
    reply = post(
        conf,
        "/chat/completions",
        {
            "model": conf["model"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        },
    )
    try:
        return reply["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ApiError("the chat reply had no message content") from None
