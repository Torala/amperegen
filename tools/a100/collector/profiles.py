"""Strict parsers for the AmpereGen v0.3.2 / 12ca42d test runner."""
import csv
import json
import math
import re
from statistics import median
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT/"kit"
if (ROOT/"probe").is_dir():
    sys.path.insert(0, str(ROOT/"probe/tools/a100"))
else:
    # In a source checkout, use the local benchmark and kit checkout.
    sys.path[:0] = [str(ROOT), str(ROOT.parent)]
    KIT = ROOT.parents[1]/"build/engine-tuning-kit"
from report import assess


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def table(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8-sig") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)


def values(line):
    return {k: float(v) for k, v in re.findall(r"([\w+]+)=\s*(-?\d+(?:\.\d+)?)", line)}


def expect(condition, reason):
    if not condition:
        raise ValueError(reason)


def components(log, block=None):
    """All component times are milliseconds. Event sums are distinct from wall timings."""
    rows, parity = [], []
    last = None
    for raw in log.splitlines():
        line = raw.strip()
        if line.startswith("[T="):
            last = dict(kind="prefill", **values(line))
            last["pp_tps"] = float(re.search(r"\(([\d.]+) tok/s", line)[1])
        elif line.startswith("[Verify C="):
            last = dict(kind="verify_only", **values(line))
            last["moe"] = last["route"] + last["nvfp4"] + last["sh"]
        elif line.startswith("propose="):
            last = dict(kind="steps", b=block, **values(line.replace(f"target_verify(b={block})", "verify")))
        elif line.startswith("[Target q="):
            last = dict(kind="target", **values(line))
        elif line.startswith("[GRAPH b="):
            last = dict(kind="graph", **values(line))
        elif match := re.match(r"(HC|GDN|QSA|MoE)\s+\(\d+x\):", line):
            expect(last is not None, "分项缺少对应的主记录")
            last.update({match[1].lower()+"_"+k: v for k, v in values(line).items()})
            continue
        elif "Parity:" in line:
            m = re.fullmatch(r"\[(\S+)] Parity: (\d+)/(\d+) EXACT \| Base q=1: ([\d.]+) tok/s "
                             r"\(([\d.]+) ms/tok\) \| DFlash2 b=(\d+): ([\d.]+) tok/s "
                             r"\(([\d.]+) ms/step, tau=([\d.]+), ([\d.]+)x speedup\)", line)
            expect(m and m[2] == m[3] and int(m[6]) == block, "投机校验失败或格式不符")
            parity.append(dict(case=m[1], tokens=int(m[3]), block=block, q1_tps=float(m[4]),
                               q1_ms=float(m[5]), raw_tps=float(m[7]), ms_step=float(m[8]),
                               tau=float(m[9]), raw_ratio=float(m[10])))
            continue
        else:
            continue
        rows.append(last)
    if block is None:
        expect([r.get("T") for r in rows if r["kind"] == "prefill"] == [512, 2048, 4096, 8192],
               "预填充输出不完整")
        expect([(r["C"], r["b"], r["T"]) for r in rows if r["kind"] == "verify_only"]
               == [(1,8,8),(4,8,32),(8,8,64)], "并发验证分项缺失")
    else:
        expect(log.rstrip().endswith("=== QWEN4 DFLASH2 TEST: ALL PASS ===") and
               [(p["case"], p["tokens"]) for p in parity] == [("1-SHORT", 256), ("2-LONG-SPARSE", 48)],
               "DFlash2 长短文本校验缺失")
        expect([r["kind"] for r in rows] == ["steps", "target", "graph"] and
               rows[1]["q"] == rows[2]["b"] == block, "投机分项缺失")
    for row in rows:
        keys = {"prefill": "wall pp_tps hc gdn qsa moe ple lm moe_nvfp4",
                "verify_only": "graph moe hc qsa gdn", "target": "sum hc gdn qsa moe ple lm moe_nvfp4",
                "steps": "propose verify argmax+accept commit draft_mat SUM",
                "graph": "FULL propose verify draft_lm topk16 epi"}[row["kind"]].split()
        expect(all(k in row and math.isfinite(row[k]) for k in keys), f"缺少分项 {row['kind']}")
        expect(row[keys[0]] > 0, "无效的计时结果")
    return rows, parity


def abba(log, out, reps):
    result = assess(log, KIT)
    expect(result["reps"] == reps and result["requested_tokens"] == 128, "ABBA 参数不一致")
    records = []
    groups = defaultdict(list)
    for line in log.splitlines():
        if not line.startswith("DECODE "):
            continue
        row = values(line)
        arm = re.search(r" arm=(\S+)", line)[1]
        b = int(arm[1:]) if arm != "control" else 8
        expect(row["us_token"] > 0 and row["ms_step"] > 0 and 1 <= row["tau"] <= b and row["steps"] > 0,
               "非法 ABBA 行")
        row.update(arm=arm, effective_tps=1e6 / row["us_token"], accept_pct=100*(row["tau"]-1)/(b-1))
        records.append(row)
        groups[row["visit"], row["rep"]].append(arm)
    order = ["b8", "b4", "b6", "control", "control", "b6", "b4", "b8"]
    expect(set(groups) == {(i+1,j) for i in range(result["control"]["n"]) for j in range(reps)}
           and all(v == order for v in groups.values()), "ABBA 轮次、顺序或样本不完整")
    result["medians"] = {}
    for arm in dict.fromkeys(order):
        result["medians"][arm] = {k: round(median(r[k] for r in records if r["arm"] == arm), 4)
                                  for k in ["effective_tps", "ms_step", "tau", "accept_pct", "us_token"]}
    table(out/"decode.csv", records)
    save(out/"screen.json", result)
    return dict(status=result["status"], medians=result["medians"], unstable=len(result["unstable"]),
                ratios={k: v["median_ratio"] for k,v in result["candidates"].items()},
                control_ratio=result["control"]["median_ratio"],
                passed=[a["arm"] for a in result["passed"]], leaning=[a["arm"] for a in result["leaning"]])


def telemetry(path):
    fields = ["used_mib","gpu_pct","memory_pct","power_w","temp_c","sm_mhz","mem_mhz"]
    series = {k: [] for k in fields}
    for row in csv.reader(path.read_text(errors="replace").splitlines()):
        if len(row) != 1 + len(fields):
            continue
        for k, s in zip(fields, row[1:]):
            try:
                number = float(s)
                if math.isfinite(number):
                    series[k].append(number)
            except ValueError:
                continue
    expect(series["used_mib"], "GPU 监控没有收到有效显存数据")
    return {k: dict(samples=len(v), peak=max(v), median=median(v), minimum=min(v))
            for k,v in series.items() if v}
