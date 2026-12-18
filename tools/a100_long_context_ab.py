#!/usr/bin/env python3
"""Compare long-context prefill stability on one or two already-running AmpereGen servers."""

import argparse
import json
import time
import urllib.error
import urllib.request

LENGTHS = (65535, 65536, 65537, 72000, 84829, 84841)


def request(endpoint, model, length, timeout):
    # Keep values in-vocabulary and avoid common special-token ranges.
    prompt = [100 + ((length + i) % 30000) for i in range(length)]
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0,
        "stream": False,
    }, separators=(",", ":")).encode()
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = json.loads(response.read())
            elapsed = time.monotonic() - start
            usage = payload.get("usage", {})
            got = usage.get("prompt_tokens")
            if got != length or usage.get("completion_tokens") != 1:
                raise RuntimeError(f"truncated prompt: expected {length} tokens, got {got}")
            if not payload.get("choices") or payload["choices"][0].get("finish_reason") not in ("length", "stop"):
                raise RuntimeError("completion response has no choices")
            return {"tokens": length, "seconds": round(elapsed, 3), "status": "ok",
                    "reported_prompt_tokens": got}
    except urllib.error.HTTPError as exc:
        detail = exc.read(4096).decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", help="Original server URL, for example http://127.0.0.1:10003")
    parser.add_argument("--candidate", help="Patched server URL, for example http://127.0.0.1:10004")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()

    if not (args.baseline or args.candidate):
        parser.error("provide --candidate or --baseline")
    failed = False
    for round_index, length in enumerate(LENGTHS):
        row = {"tokens": length}
        endpoints = (("baseline", args.baseline), ("candidate", args.candidate))
        if round_index % 2:
            endpoints = tuple(reversed(endpoints))
        for name, endpoint in endpoints:
            if not endpoint:
                continue
            try:
                row[name] = request(endpoint, args.model, length, args.timeout)
            except Exception as exc:
                failed = True
                row[name] = {"status": "failed", "error": str(exc)}
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
