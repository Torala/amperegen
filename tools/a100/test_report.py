"""Protocol integration tests, using artificial timings only. Set KIT to the pinned repository."""
import os
from pathlib import Path
import unittest

from report import assess


def fixture(reps=7, control=1000):
    text = [f"DFlash2 greedy, test reps={reps} max_new=128 candidates=b4 b6 control prompt_lengths=10 20 30 "]
    for visit in range(1, 4):
        for arm, role, us in [("b8", "base1", 1000), ("b8", "base2", 1000),
                              ("b4", "cand", 900), ("b6", "cand", 1100), ("control", "cand", control)]:
            text.append(f"KI v={visit} L=0 P=dflash arm={arm} us={us} lo={us} hi={us} "
                        f"p10={us} p90={us} exact=1 role={role}")
            if role == "cand":
                text.extend([f"KI_PAIR v={visit} L=0 P=dflash arm={arm} b=1000 c={us}"] * (2 * reps))
    text.append("=== QWEN4 DFLASH2 TEST: ALL PASS ===")
    return "\n".join(text)


@unittest.skipUnless(os.environ.get("KIT"), "set KIT to the local engine-tuning-kit checkout")
class ReportTest(unittest.TestCase):
    def evaluate(self, log):
        return assess(log, Path(os.environ["KIT"]).resolve())

    def test_fast_does_not_promote(self):
        report = self.evaluate(fixture(reps=3))
        self.assertEqual(report["status"], "fast_screen_only")
        self.assertEqual(report["passed"], [])

    def test_slow_with_clean_control(self):
        report = self.evaluate(fixture())
        self.assertEqual([x["arm"] for x in report["passed"]], ["b4"])
        self.assertEqual([x["arm"] for x in report["fast_drop"]], ["b6"])

    def test_bad_control_blocks_promotion(self):
        for timing in (930, 1070):
            report = self.evaluate(fixture(control=timing))
            self.assertEqual(report["status"], "repeat_noisy_control")
            self.assertEqual(report["passed"], [])

    def test_fail_closed(self):
        for broken in (fixture()[:-7], fixture().replace("exact=1", "exact=0", 1),
                       fixture().replace("KI_PAIR", "DROP", 1), fixture().replace("KI v=", "DROP v=", 1)):
            with self.assertRaises(ValueError):
                self.evaluate(broken)


if __name__ == "__main__":
    unittest.main()
