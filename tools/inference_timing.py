"""Debug timings for local rendering and synchronous Ollama requests."""

from time import perf_counter


def timed_chat(client, *, label, debug, **request):
    if not debug:
        return client.chat(**request)

    images = sum(len(message.get("images") or ()) for message in request["messages"])
    context = (request.get("options") or {}).get("num_ctx", "server default")
    prefix = f"[Ollama] {label} | {request['model']} | images={images} ctx={context}"
    print(f"{prefix} | started", flush=True)
    start = perf_counter()
    try:
        response = client.chat(**request)
    except (Exception, KeyboardInterrupt) as exc:
        print(f"{prefix} | {type(exc).__name__} after {perf_counter() - start:.2f}s", flush=True)
        raise

    elapsed = perf_counter() - start
    fields = {
        "server": "total_duration", "load": "load_duration",
        "prompt": "prompt_eval_duration", "generate": "eval_duration",
    }
    durations = [f"{name}={value / 1e9:.2f}s" for name, field in fields.items()
                 if (value := response.get(field)) is not None]
    tokens = [f"{name}={value}" for name in ("prompt_eval_count", "prompt_eval_cached_count", "eval_count")
              if (value := response.get(name)) is not None]
    print(" | ".join([prefix, f"wall={elapsed:.2f}s", *durations, *tokens]), flush=True)
    return response


def timed_render(render, *args, label, debug, **kwargs):
    if not debug:
        return render(*args, **kwargs)

    print(f"[Render] {label} | started", flush=True)
    start = perf_counter()
    try:
        return render(*args, **kwargs)
    finally:
        print(f"[Render] {label} | wall={perf_counter() - start:.2f}s", flush=True)
