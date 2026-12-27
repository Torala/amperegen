#!/usr/bin/env python3
"""Single-card collection for the pinned AmpereGen Ubuntu offline bundle."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import signal
import sys
import tarfile
import tempfile
import time
import traceback

from host import digest, PROBE, MODEL, DRAFT, child, gpu, inventory, monitor, verify
from profiles import ROOT, abba, components, expect, save, table
from serving import MODES, serve, compare


DEV = ROOT.parent/"build/sm80/amperegen"
# Phase name -> mode, development binary, flags, extra paired control
RETEST = {
    "http-q1": ("q1", True, (), None),
    "http-stock-q1": ("q1", False, (), None),
    "http-stock-b8": ("b8", False, (), "http-stock-q1"),
    "http-b8": ("b8", True, ("--q4-full-verify",), "http-stock-b8"),
    "http-bn16": ("b8", True, ("--q4-w13-bn16",), "http-b8"),
    "http-compact": ("b8", True, ("--q4-compact-verify",), "http-b8"),
    "http-mtp4": ("mtp4", True, ("--q4-full-verify",), None),
    "http-mtp4-compact": ("mtp4", True, ("--q4-compact-verify",), "http-mtp4"),
    "http-b8-repeat": ("b8", True, ("--q4-full-verify",), "http-b8"),
    "http-q1-repeat": ("q1", True, (), None),
}
# Production-aligned benchmark (ctx=1M, max_running=8, kv=12, chunked=4096, dense-fp8=on, trace off)
PROD = {
    "prod-stock-b8": ("b8", False, (), None),
    "prod-dev-default-b8": ("b8", True, (), "prod-stock-b8"),
    "prod-dev-compact8-b8": ("b8", True, ("--q4-compact-verify",), "prod-stock-b8"),
    "prod-dev-mtp4": ("mtp4", True, (), "prod-stock-b8"),
    "prod-dev-mtp4-compact8": ("mtp4", True, ("--q4-compact-verify",), "prod-dev-mtp4"),
}


def stages(mode):
    if mode=="retest":
        return list(RETEST)
    if mode=="prod":
        return list(PROD)
    names = []
    if mode in ("core","all"):
        names += ["prefill","step-b8","step-b6","step-b4","fast"]
    if mode in ("slow","all"):
        names += ["slow"]
    if mode in ("http","all"):
        names += ["http-"+arm for arm in MODES]
    return names


def probe(name, model, draft, visits):
    common = ["--model-dir", str(model)]
    if name == "prefill":
        return [str(PROBE),"--profile-qwen4-prefill",*common,"--ple-offload","cpu"]
    common.extend(["--draft-dir",str(draft)])
    if name.startswith("step-"):
        return [str(PROBE),"--test-qwen4-dflash",*common,"--ple-offload","cpu",
                "--block-size",name[-1],"--max-new","256"]
    return [str(PROBE),"--probe-qwen4-dflash",*common,"--visit-file",str(visits),
            "--base","b8","--cands","b4,b6,control","--proj","dflash","--warmup","1",
            "--max-new","128","--reps","7" if name=="slow" else "3"] + (["--plan-only"] if name=="plan" else [])


def run_probe(args, out, env):
    save(out/"command.json",args)
    with (out/"probe.log").open("wb") as stdout, (out/"engine.log").open("wb") as stderr:
        with child(args, cwd=out, stdout=stdout, stderr=stderr, env=env) as proc:
            code = proc.wait(timeout=5400)
    expect(code==0, f"{out.name} 测试退出码 {code}，详见该阶段的 engine.log 和 probe.log")
    return (out/"probe.log").read_text(errors="replace")


def engine_stats(out):
    log = (out/"engine.log").read_text(errors="replace")
    requests = []
    pattern = (r"Done req=#(\d+) finish=(\S+) \| PP: (\d+) tok \((\d+) cached, .*?\) in [\d.]+s "
               r"\(([\d.]+) tok/s\) \| TG: (\d+) tok in [\d.]+s \(([\d.]+) tok/s\) \| "
               r"accept: ([\d.]+) tok/step \(([\d.]+)%\) \| TTFT: ([\d.]+)s \| KV: ([\d.]+)%")
    for match in re.finditer(pattern, log):
        requests.append(dict(zip(("id","finish","input","cached","pp_tps","generated","tg_tps",
                                  "tau","accept_pct","ttft_s","kv_pct"), match.groups())))
    table(out/"server-requests.csv",requests)
    return [s for s in log.splitlines() if any(t in s for t in (
        "[cuda] GPU", "fast-scales=", "[scheduler] Ready", "[scheduler] Clamping",
        "[dflash] Ready", "VRAM=", "draft_lm="))]


def markdown(summary):
    lines = ["# AmpereGen A100 采集报告", "", "状态　"+summary["status"], ""]
    if summary.get("current"):
        lines += ["中止阶段　"+summary["current"], ""]
    if summary.get("error"):
        lines += ["未完成　"+summary["error"], ""]
    for warning in summary["warnings"]:
        lines += ["**注意**　"+warning, ""]
    if "host" in summary:
        card = summary["host"]["gpu"]
        lines += [f'{card["name"]}　{card["memory.total"]} MiB　驱动 {card["driver_version"]}', ""]
    data = summary["phases"]
    if data:
        lines += ["|阶段|总秒数（含加载）|显存采样峰值 MiB|最高功耗 W|最高温度 °C|SM 频率中位 MHz|",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, entry in data.items():
            g = entry["gpu"]
            lines.append("|"+"|".join(map(str,[name,entry["elapsed_s"],g["used_mib"]["peak"],
                         g.get("power_w",{}).get("peak","—"),g.get("temp_c",{}).get("peak","—"),
                         g.get("sm_mhz",{}).get("median","—")]))+"|")
    if "prefill" in data:
        lines += ["","## 独立预填充与目标模型验证","",
                  "|类型|输入或并发|总耗时 ms|预填充 tok/s|HC ms|GDN ms|QSA ms|MoE ms|LM ms|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in data["prefill"]["components"]:
            lines.append("|"+"|".join(map(str,[r["kind"],int(r.get("C",r["T"])),r.get("wall",r.get("graph")),
                         r.get("pp_tps","—"),r["hc"],r["gdn"],r["qsa"],round(r["moe"],3),r["lm"]]))+"|")
        lines += ["","verify_only 仅覆盖目标验证。分项和总耗时分别采样，不直接相加。"]
    steps = [e for n,e in data.items() if n.startswith("step-")]
    if steps:
        lines += ["","## DFlash2 CUDA Graph 单步计时","",
                  "|块长|整步 ms|草稿 ms|验证 ms|其余 ms|短/长文本逐 token 一致|",
                  "|---|---:|---:|---:|---:|---|"]
        for e in steps:
            r = e["components"][-1]
            lines.append(f'|{int(r["b"])}|{r["FULL"]}|{r["propose"]}|{r["verify"]}|{r["epi"]}|256/256、48/48|')
        lines += ["","短、长输入的 q=1 原始对照见各阶段 parity.csv。旧程序的 raw_tps 包含末步超额提交。"]
    for name in ["fast","slow"]:
        if name not in data:
            continue
        e = data[name]
        lines += ["",f'## 单路对照 {name} · {e["status"]}',"",
                  "|方案|有效 tok/s 中位|ms/步|提交 token/步|接受率 %|",
                  "|---|---:|---:|---:|---:|"]
        for arm, row in e["medians"].items():
            lines.append(f'|{arm}|{row["effective_tps"]}|{row["ms_step"]}|{row["tau"]}|{row["accept_pct"]}|')
        lines += ["",f'同配置耗时比 {e["control_ratio"]}，不稳定样本 {e["unstable"]}。'
                  '上述中位数含全部样本，筛选只使用稳定样本。']
        lines += ["", "相对 b8 的稳定样本耗时比　"+"，".join(
            f"{k} {v}" for k,v in e["ratios"].items())+"。越小越快，None 表示没有稳定样本。"]
        if name == "slow" and e["status"]=="slow_screen_only":
            lines += ["","候选通过慢筛　"+("、".join(e["passed"]) or "无")+"。仍需对照真实服务和输出正确性。"]
    services = [(n,e) for n,e in data.items() if n.startswith("http-")]
    if services:
        lines += ["","## 本机回环服务","",
                  "|模式|场景|请求数|实际输入中位|总 tok/s|单路 tok/s|首字 ms P50/P95|每 token ms P50/P95|与 q1 不同数|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for n,e in services:
            for r in e["rows"]:
                diff = e.get("comparison",{}).get(r["case"],{}).get("different","—")
                lines.append(f'|{n}|{r["case"]}|{r["n"]}|{r["prompt_tokens"]}|{r["total_tps"]}|{r["user_tps"]}|'
                             f'{r["ttft_ms"]}/{r["ttft_p95"]}|{r["tpot_ms"]}/{r["tpot_p95"]}|{diff}|')
        if summary.get("mode")=="retest":
            lines += ["", "主表对照开发版 q1。开发版互比逐 token 核对生成 ID，涉及原版时只比较文本哈希、生成数和结束原因。",
                      "", "|额外对照|c1 差异|c2 差异|c4 差异|", "|---|---:|---:|---:|"]
            for n,e in services:
                if "control" in e:
                    counts = [str(e["control"][k]["different"]) for k in ("c1","c2","c4")]
                    lines.append("|"+n+" vs "+RETEST[n][3]+"|"+"|".join(counts)+"|")
            lines += ["", "阶段顺序会受温度和频率影响。请检查两组重复测试及 gpu.csv，再看吞吐。"]
        else:
            lines += ["","HTTP 只比较相同输入的输出文本哈希、计数与结束原因。短样本 P95 仅作参考。"]
    return "\n".join(lines)+"\n"


def collect(args, out, summary):
    bundle = args.bundle.resolve()
    visits = args.visits.resolve()
    model, draft = (bundle/"03-models"/n for n in (MODEL,DRAFT))
    env = {k:v for k,v in os.environ.items() if not k.startswith("AMPEREGEN_") and k != "LD_PRELOAD"}
    print("核验工具、配置、模型和运行库…", flush=True)
    rt, summary["inputs"] = verify(bundle, visits, args.full_hash)
    env["LD_LIBRARY_PATH"] = str(rt/"lib/amperegen")
    plan = run_probe(probe("plan", model, draft, visits), out, env)
    expect("prompt_lengths=" in plan, "探针预演失败")
    print(plan.strip(),flush=True)
    summary["planned"] = stages(args.mode)
    if args.mode in ("plan", "retest", "prod"):
        expect(DEV.is_file() and os.access(DEV, os.X_OK), "请从新版完整测试包运行")
        summary["inputs"]["dev_sha256"] = digest(DEV)
        print("开发版 SHA256",summary["inputs"]["dev_sha256"],flush=True)
    if args.mode == "plan":
        summary["status"] = "预演通过，未加载模型或测速"
        return
    card = gpu(args.gpu)
    summary["host"] = inventory(out, card)
    env["CUDA_VISIBLE_DEVICES"] = card["uuid"]
    available = summary["host"]["memory"]
    expect(available.get("MemTotal_KiB",0) >= 128*1024*1024,
           "目标服务器物理内存不足 128 GiB")
    expect(available.get("MemAvailable_KiB",0) >= 24*1024*1024,
           "主机可用内存不足 24 GiB，PLE 表约需 20.5 GB 锁页内存")
    limit = available.get("memory.max","max")
    if limit.isdigit():
        expect(int(limit) >= 21*1024**3, "容器内存上限不足，请检查 cgroup 限制")
    os.environ.update(NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    for i,name in enumerate(summary["planned"],1):
        print(f'[{i}/{len(summary["planned"])}] {name}',flush=True)
        summary["current"] = name
        save(out/"summary.json",summary)
        directory = out/name
        directory.mkdir()
        fresh = gpu(args.gpu)
        expect(fresh["uuid"] == card["uuid"], "GPU 编号发生变化")
        start = time.monotonic()
        with monitor(directory, card["uuid"], args.gpu) as stats:
            if args.mode in ("retest", "prod"):
                table_map = PROD if args.mode == "prod" else RETEST
                arm,dev,flags,control = table_map[name]
                profile = "prod" if args.mode == "prod" else "diag"
                data = serve(rt,model,draft,arm,directory,env,args.rounds,False,DEV if dev else None,flags,
                             profile=profile, trace_ids=args.trace_ids)
                data["binary"] = "dev" if dev else "stock"
                base_ref = "prod-stock-b8" if args.mode == "prod" else "http-q1"
                for ref in (base_ref, control):
                    if not ref or ref==name:
                        continue
                    trace = args.trace_ids and dev and table_map[ref][1]
                    diffs = compare(out/ref/"requests.jsonl",directory/"requests.jsonl",trace=trace,
                                    report=directory/f"diff-vs-{ref}.json", rounds=args.rounds)
                    data["comparison" if ref==base_ref else "control"]=diffs
                    if any(v["different"] for v in diffs.values()):
                        summary["warnings"].append(f"{name} 与 {ref} 输出有差异，见该阶段 diff-vs-{ref}.json")
            elif name.startswith("http-"):
                data = serve(rt,model,draft,name[5:],directory,env,args.rounds,name=="http-b8")
                if name!="http-q1":
                    data["comparison"] = compare(out/"http-q1/requests.jsonl",directory/"requests.jsonl")
                    if any(v["different"] for v in data["comparison"].values()):
                        summary["warnings"].append(name+" 与 q1 的 HTTP 输出存在差异，不能直接采用")
            else:
                log = run_probe(probe(name,model,draft,visits), directory, env)
                if name in ("fast","slow"):
                    data = abba(log, directory, 7 if name=="slow" else 3)
                    if data["status"] == "repeat_noisy_control":
                        summary["warnings"].append(name+" 同配置对照不稳定，请排除干扰后复测")
                else:
                    rows, parity = components(log, None if name=="prefill" else int(name[-1]))
                    table(directory/"components.csv", rows)
                    table(directory/"parity.csv", parity)
                    data = dict(components=rows, parity=parity)
        data.update(gpu=stats, elapsed_s=round(time.monotonic()-start,3), startup=engine_stats(directory))
        summary["phases"][name] = data
        summary.pop("current")
        save(out/"summary.json",summary)
        time.sleep(1)
    summary["status"] = "完成，需复核" if summary["warnings"] else "完成"


def main():
    parser = argparse.ArgumentParser(description="AmpereGen v0.3.2 单卡采集。默认仅预演。")
    parser.add_argument("bundle",type=Path,help="原始离线包根目录")
    parser.add_argument("--mode",choices=["plan","retest","prod","core","slow","http","all"],default="plan")
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--visits",type=Path,default=ROOT/"probe/tools/a100/visits.txt")
    parser.add_argument("--rounds",type=int,default=6,help="HTTP 每档并发的正式轮数")
    parser.add_argument("--trace-ids",action="store_true",help="开启 --trace-generated-ids（默认关闭，仅排错时开启）")
    parser.add_argument("--full-hash",action="store_true",help="额外校验全部模型权重的 SHA-256")
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    args = parser.parse_args()
    if args.gpu < 0 or not 1<=args.rounds<=100:
        parser.error("GPU 编号不能为负，HTTP 轮数须为 1 至 100")
    os.umask(0o077)
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    args.output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(tempfile.mkdtemp(prefix=f"{stamp}-{args.mode}-gpu{args.gpu}-",dir=args.output.resolve()))
    print("结果目录", out, flush=True)
    summary = dict(utc=stamp,status="运行中",mode=args.mode,gpu_index=args.gpu,
                   http_rounds=args.rounds,phases={},warnings=[])
    rc = 0
    try:
        collect(args,out,summary)
        if summary["warnings"]:
            rc = 2
    except (Exception,KeyboardInterrupt) as exc:
        summary.update(status="未完成",error=str(exc) or "已中止")
        (out/"error.txt").write_text(traceback.format_exc())
        print(summary["error"],file=sys.stderr)
        rc = 1
    finally:
        save(out/"summary.json",summary)
        (out/"报告.md").write_text(markdown(summary),encoding="utf8")
        archive = out.with_name(out.name+".tar.gz")
        with tarfile.open(archive,"x:gz") as tar:
            tar.add(out,arcname=out.name)
        print(summary["status"], "结果包",archive,flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
