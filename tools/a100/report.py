"""Assess a complete single-stream probe log with engine-tuning-kit b897a94."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys


def assess(log, kit):
    # The original kit is an external dependency. Keep its protocol and thresholds.
    sys.path.insert(0, str(kit / "tools" / "kernel-iter"))
    import measure
    import screen
    config = json.loads((kit / "tools/kernel-iter/config.example.json").read_text())
    if not log.rstrip().endswith("=== QWEN4 DFLASH2 TEST: ALL PASS ==="):
        raise ValueError("incomplete probe log or token parity failure")
    header = re.findall(r"^DFlash2 greedy, .*?reps=(\d+) max_new=(\d+) candidates=(.+?) prompt_lengths=([\d ]+)$",
                        log, flags=re.MULTILINE)
    if len(header) != 1:
        raise ValueError("expected one probe per log")
    reps, tokens, names, lengths = header[0]
    arms = names.split()
    visits = range(1, len(lengths.split()) + 1)
    if "control" not in arms or len(visits) < 3 or len(set(arms)) != len(arms):
        raise ValueError("need control and >=3 visits with distinct arm names")
    rows, pairs, _ = measure.parse(config, log)
    expected = Counter((i, name, "cand") for i in visits for name in arms)
    expected.update((i, "b8", role) for i in visits for role in ("base1", "base2"))
    if Counter((r["visit"], r["arm"], r["role"]) for r in rows) != expected:
        raise ValueError("missing or duplicate KI rows")
    if Counter((r["visit"], r["arm"]) for r in pairs) != Counter(
            {(i, a): 2 * int(reps) for i in visits for a in arms}):
        raise ValueError("incomplete KI_PAIR rows")
    if any(r["exact"] != 1 or r["us"] <= 0 for r in rows):
        raise ValueError("failed parity or invalid timing")
    th = config["thresholds"]
    agg, unstable = measure.aggregate(rows, th["stable_tol_p10"], pairs)
    control = agg.pop("control")
    keep, drop = screen.fast_screen(agg, th["fast_max_ratio"], th["min_stable_visits"])
    result = dict(unit="us/output token", requested_tokens=int(tokens), reps=int(reps),
                  control=control, unstable=unstable, candidates=agg, fast_keep=keep,
                  fast_drop=drop, passed=[], leaning=[], failed=[])
    # Same configuration must not 'win'. This local 2% A/A gate is in
    # addition to the kit's per-visit p10 stability and paired sign tests.
    if (control["n_stable"] < th["min_stable_visits"] or
            abs(control["median_ratio"] - 1) > 0.02 or
            screen.slow_verdict({"control": control})[0]):
        result["status"] = "repeat_noisy_control"
    elif int(reps) < 7:
        result["status"] = "fast_screen_only"
    else:
        result["status"] = "slow_screen_only"
        filtered = {row["arm"]: agg[row["arm"]] for row in keep}
        result["passed"], result["failed"], result["leaning"] = screen.slow_verdict(
            filtered, th["slow_min_robust_wins"], th["min_stable_visits"], th["sign_suspect"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--kit", type=Path, required=True, help="engine-tuning-kit repository")
    args = parser.parse_args()
    report = assess(args.log.read_text(encoding="utf-8"), args.kit.resolve())
    print(json.dumps(report, indent=2))
    sys.exit(2 if report["status"] == "repeat_noisy_control" else 0)
