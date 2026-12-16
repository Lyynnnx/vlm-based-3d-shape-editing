"""Send insertion decision requests to llama.cpp's OpenAI-compatible API."""

import base64
import mimetypes
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import requests


def llama_server_chat(url, model, timeout, *, label, debug, messages, options):
    converted = []
    for message in messages:
        content = [{"type": "text", "text": message["content"]}]
        for filename in message.get("images", ()):
            path = Path(filename)
            mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}})
        converted.append({"role": message["role"], "content": content})

    request_id = uuid4().hex[:12]
    prefix = f"[llama-server] {label} | {model} | request={request_id}"
    if debug:
        print(f"{prefix} | started", flush=True)
    started = perf_counter()
    try:
        response = requests.post(
            f"{url.rstrip('/')}/v1/chat/completions",
            headers={"Connection": "close", "X-Request-ID": request_id},
            json={"model": model, "messages": converted, "response_format": {"type": "json_object"},
                  "temperature": options.get("temperature", 0.0),
                  "max_tokens": options.get("num_predict", 512)},
            timeout=(5, timeout),
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        detail = exc.response.text[:500] if exc.response is not None else str(exc)
        raise RuntimeError(f"{prefix} failed after {perf_counter() - started:.1f}s: {detail}") from exc

    payload = response.json()
    if debug:
        print(f"{prefix} | wall={perf_counter() - started:.2f}s | "
              f"usage={payload.get('usage')} timings={payload.get('timings')}", flush=True)
    return payload["choices"][0]
