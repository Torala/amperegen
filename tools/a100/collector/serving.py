"""Loopback HTTP tests against a private, temporary child process only."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import socket
from statistics import median
import time
from urllib.request import build_opener, ProxyHandler

from bench_standard import OpenAIClient, TokenCalibrator, percentile
from host import MODEL, child
from profiles import expect, save, table

MODES = {"q1": ("NONE",0), "b8": ("DFLASH",8), "b6": ("DFLASH",6),
         "b4": ("DFLASH",4), "mtp4": ("QWEN4_MTP",4)}


def launch(rt, model, draft, name, port, profile="diag"):
    algorithm, block = MODES[name]
    if profile == "prod":
        args = [str(rt/"bin/amperegen"), "--model-path", str(model), "--served-model-name", MODEL,
                "--host", "127.0.0.1", "--port", str(port), "--ple-offload", "cpu", "--dense-fp8", "on",
                "--context-length", "1048576", "--max-running-requests", "8", "--kv-pool-gb", "12",
                "--chunked-prefill-size", "4096", "--prefix-cache-slots", "4", "--no-auto-truncate"]
    else:
        args = [str(rt/"bin/amperegen"), "--model-path", str(model), "--served-model-name", MODEL,
                "--host", "127.0.0.1", "--port", str(port), "--ple-offload", "cpu", "--dense-fp8", "off",
                "--context-length", "32768", "--max-running-requests", "4", "--kv-pool-gb", "4",
                "--chunked-prefill-size", "2048", "--prefix-cache-slots", "4", "--no-auto-truncate"]
    if algorithm == "DFLASH":
        args += ["--draft-path", str(draft)]
    return args + (["--block-size", str(block)] if block else ["--no-spec"])


def owns_port(pid, port):
    # A bind race must never send prompts to a service we did not start.
    suffix = f"0100007F:{port:04X}"
    fds = Path(f"/proc/{pid}/fd")
    try:
        sockets = {os.readlink(f) for f in fds.iterdir()}
        return any(row[1] == suffix and row[3] == "0A" and f"socket:[{row[9]}]" in sockets
                   for row in (s.split() for s in Path("/proc/net/tcp").read_text().splitlines()[1:]))
    except FileNotFoundError:
        return False


def serve(rt, model, draft, name, out, env, rounds, depths, binary=None, flags=(), profile="diag", trace_ids=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = launch(rt, model, draft, name, port, profile=profile)
    if binary:
        args[0] = str(binary)
        if trace_ids:
            args.append("--trace-generated-ids")
        args.extend(["--vision", "off", *flags])
    save(out/"command.json", args)
    url = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    def get(path):
        with opener.open(url+path, timeout=15) as response:
            return response.read().decode()
    start = time.monotonic()
    with (out/"engine.log").open("wb") as log, child(args, env=env, stdout=log, stderr=log, cwd=out) as proc:
        def guard():
            expect(proc.poll() is None and owns_port(proc.pid, port), "临时服务已退出或端口归属不符")
        while not owns_port(proc.pid, port):
            expect(proc.poll() is None, f"服务启动失败，见 {out.name}/engine.log")
            expect(time.monotonic()-start < 900, "启动超时")
            time.sleep(.5)
        guard()
        info = json.loads(get("/get_server_info"))
        save(out/"server-start.json", info)
        if binary:
            expect(info.get("vision") is False and info.get("trace_generated_ids") is bool(trace_ids) and
                   info.get("q4_compact_verify") == ("--q4-full-verify" not in flags) and
                   info.get("q4_compact_verify_max_batch") == (0 if "--q4-full-verify" in flags else 8 if "--q4-compact-verify" in flags else 4) and
                   info.get("q4_w13_bn16") == ("--q4-w13-bn16" in flags), "开发版诊断参数不符")
        ready = round(time.monotonic()-start, 3)
        expected_ctx = 1048576 if profile == "prod" else 32768
        expected_max_req = 8 if profile == "prod" else 4
        expect((info["speculative_algorithm"], info["speculative_num_draft_tokens"]) == MODES[name]
               and info["served_model_name"] == MODEL and info["context_length"] == expected_ctx
               and info["max_running_requests"] == expected_max_req, "服务实际参数不匹配")
        (out/"metrics-before.txt").write_text(get("/metrics"))
        client = OpenAIClient(url, MODEL, thinking="off", temperature=0.0, seed=42, timeout=300)
        client.generate("Count from 1 to 20.", 24)
        cal = TokenCalibrator(client, "amperegen-fixed")
        calibration = cal.calibrate()
        save(out/"calibration.json", calibration)
        expect(calibration["calibrated"], "输入长度校准失败")
        requests, batches = [], []
        with (out/"requests.jsonl").open("w") as raw:
            def batch(label, prompts, rep, max_tokens=128, warmup=False):
                guard()
                c = len(prompts)
                start = time.monotonic()
                with ThreadPoolExecutor(max_workers=c) as pool:
                    futures = [pool.submit(client.generate, prompt, max_tokens) for prompt in prompts]
                    responses = [f.result() for f in futures]
                elapsed = time.monotonic()-start
                for k, row in enumerate(responses):
                    for field in ("content_text", "text_preview"):
                        row.pop(field, None)
                    row.update(case=label, trial=rep, worker=k, concurrency=c, warmup=warmup,
                               prompt_sha256=hashlib.sha256(prompts[k].encode()).hexdigest())
                    if binary and trace_ids:
                        ids = row.get("generated_ids")
                        expect(isinstance(ids,list) and len(ids)==row["completion_tokens"] and
                               all(type(i) is int and i>=0 for i in ids), "缺失或无效的生成 ID")
                    raw.write(json.dumps(row)+"\n")
                    raw.flush()
                    expect(not row["usage_estimated"] and row["completion_tokens"] > 1 and
                           row["finish_reason"] in ("length", "stop") and row["ttft_ms"] > 0,
                           "服务返回错误或缺少有效 token 计数")
                if not warmup:
                    requests.extend(responses)
                    batches.append(dict(case=label, trial=rep, concurrency=c, wall_s=elapsed,
                                        total_tps=sum(r["completion_tokens"] for r in responses)/elapsed))
            concurrencies = (1, 2, 4, 8) if profile == "prod" else (1, 2, 4)
            for c in concurrencies:
                for r in range(-1, rounds):
                    prompts = [cal.build_prompt_for_target_tokens(1024, 5000+100*c+10*r+i,
                               f"batch-{c}-{r}-{i}") for i in range(c)]
                    batch("c"+str(c), prompts, r, warmup=(r==-1))
            if depths:
                for n in (512,4096,8192,16384,28672):
                    for r in range(3):
                        batch("pp"+str(n), [cal.build_prompt_for_target_tokens(n, n+r, f"cold-{n}-{r}")], r)
                shared = cal.build_prompt_for_target_tokens(8192, 12345, "prefix")
                batch("prefix_first", [shared], 0)
                batch("prefix_repeat", [shared], 1)
        guard()
        save(out/"server-end.json", json.loads(get("/get_server_info")))
        (out/"metrics-after.txt").write_text(get("/metrics"))
    table(out/"http.csv", [{k:v for k,v in r.items() if k!="generated_ids"} for r in requests])
    table(out/"batches.csv", batches)
    summary = []
    for case in dict.fromkeys(r["case"] for r in requests):
        group = [r for r in requests if r["case"] == case]
        def q(k, p=50):
            return round(percentile([r[k] for r in group], p), 3)
        summary.append(dict(case=case, n=len(group), prompt_tokens=q("prompt_tokens"),
                            generated=q("completion_tokens"), user_tps=q("decode_tps"),
                            ttft_ms=q("ttft_ms"), ttft_p95=q("ttft_ms",95),
                            tpot_ms=q("tpot_ms"), tpot_p95=q("tpot_ms",95),
                            total_tps=round(median(b["total_tps"] for b in batches if b["case"]==case),2)))
    table(out/"service.csv", summary)
    return dict(startup_s=ready, rows=summary)


def compare(base, trial, *, trace=False, report=None, rounds=None):
    def index(path):
        result = {}
        for r in map(json.loads, path.read_text().splitlines()):
            if r["warmup"] or r["case"] not in ("c1","c2","c4"):
                continue
            key = r["case"], r["trial"], r["worker"]
            expect(key not in result, "重复的 HTTP 请求编号")
            result[key] = r
        return result
    a, b = index(base), index(trial)
    expect(a.keys()==b.keys() and a, "缺失 HTTP 对照项")
    if rounds is not None:
        expected = {(f"c{c}", r, i) for c in (1,2,4) for r in range(rounds) for i in range(c)}
        expect(a.keys()==expected, "并发采样数量不完整")
    result, details = {}, []
    for case in ("c1","c2","c4"):
        keys = [k for k in a if k[0] == case]
        expect(keys, "缺少并发档位")
        mismatches = 0
        for key in keys:
            x,y = a[key],b[key]
            expect(all(x[f]==y[f] for f in ("prompt_sha256","prompt_tokens")), "HTTP 输入不一致")
            changed = [f for f in ("completion_tokens","text_sha256","finish_reason") if x[f]!=y[f]]
            pos = None
            if trace:
                u,v = x["generated_ids"],y["generated_ids"]
                expect(len(u)==x["completion_tokens"] and len(v)==y["completion_tokens"], "ID 数量不符")
                if u!=v:
                    changed.append("generated_ids")
                    pos = next((i for i,(p,q) in enumerate(zip(u,v)) if p!=q),min(len(u),len(v)))
            if changed:
                mismatches += 1
                details.append(dict(case=case,trial=key[1],worker=key[2],fields=changed,
                    first_token_1based=None if pos is None else pos+1,
                    ids=None if pos is None else [seq[pos] if pos<len(seq) else None for seq in (u,v)],
                    hashes=[x["text_sha256"],y["text_sha256"]],
                    counts=[x["completion_tokens"],y["completion_tokens"]],
                    finish=[x["finish_reason"],y["finish_reason"]]))
        result[case]=dict(n=len(keys),different=mismatches)
    if report:
        save(report,details)
    return result
