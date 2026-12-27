"""Offline fixtures only. No hardware measurements or model load."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
import textwrap
from argparse import Namespace
from contextlib import contextmanager
import collect

from collect import stages, engine_stats, markdown
from host import gpu
from profiles import abba, components, telemetry
from serving import serve, compare, launch


def fake_steps(b):
    rows = [f"[{case}] Parity: {n}/{n} EXACT | Base q=1: 100.0 tok/s (10.00 ms/tok) | "
            f"DFlash2 b={b}: 200.0 tok/s (10.00 ms/step, tau=2.00, 2.00x speedup)"
            for case,n in [("1-SHORT",256),("2-LONG-SPARSE",48)]]
    rows += [f"propose=1.2 ms | target_verify(b={b})=8 ms | argmax+accept=0.1 ms | commit=0.2 ms | draft_mat=0.5 ms | SUM=10 ms",
             f"[Target q={b}] sum=8 ms | emb=0.1 ple=0.1 hc=1 gdn=2 qsa=1 moe=2 fin=0.1 lm=0.2",
             "    MoE (40x): route=0.1 nvfp4=1.80 shared=0.1",
             f"[GRAPH b={b}] FULL=10 ms | propose=1.2 (5L+sel=0.8, draft_lm=0.3, topk16=0.1) | verify=8 | epi=0.8",
             "=== QWEN4 DFLASH2 TEST: ALL PASS ==="]
    return "\n".join(rows)


def fake_abba(reps=7):
    header = f"DFlash2 greedy, dense BF16, PLE cpu, base b8, warmup=1 reps={reps} max_new=128 candidates=b4 b6 control prompt_lengths=49 49 60 "
    lines = [header]
    for v in range(1,4):
        for i in range(reps):
            for arm in ["b8","b4","b6","control","control","b6","b4","b8"]:
                us = {"b4":900,"b6":1110}.get(arm,1000)
                lines.append(f"DECODE visit={v} rep={i} arm={arm} us_token={us} ms_step=2.0 tau=2.0 steps=64")
                if arm != "b8":
                    lines.append(f"KI_PAIR v={v} L=0 P=dflash arm={arm} b=1000 c={us}")
        for arm, role, us in [("b4","cand",900),("b6","cand",1110),("control","cand",1000),
                              ("b8","base1",1000),("b8","base2",1000)]:
            lines.append(f"KI v={v} L=0 P=dflash arm={arm} us={us} lo={us} hi={us} p10={us} p90={us} exact=1 role={role}")
    return "\n".join(lines+["=== QWEN4 DFLASH2 TEST: ALL PASS ==="])


class CollectorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_profile(self):
        log = "\n".join(f"[T={n:4d}] wall=10.00 ms (600 tok/s) | emb=1 ple=1 hc=1 gdn=1 qsa=1 moe=2 fin=1 lm=1\n"
                        "  MoE (40x): route=0.2 nvfp4=1.5 shared=0.3" for n in (512,2048,4096,8192))
        log += "\n"+"\n".join(f"[Verify C={c}, b=8, T={c*8:2d}] graph=10.1 ms (800 tok/s @ 100%) | hc=1 gdn=2 qsa=3 moe(route=1 nvfp4=2 sh=1) lm=1" for c in (1,4,8))
        rows, _ = components(log)
        self.assertEqual(rows[-1]["moe"],4)
        self.assertEqual(rows[0]["moe_nvfp4"],1.5)
        with self.assertRaises(ValueError):
            components(log.splitlines()[0])

    def test_correctness(self):
        for b in [4,6,8]:
            rows, checks = components(fake_steps(b),b)
            self.assertEqual(rows[0]["verify"],8)
            self.assertEqual(checks[1]["tokens"],48)
            with self.assertRaises(ValueError):
                components(fake_steps(b).replace("256/256","255/256"),b)

    def test_pairing(self):
        self.assertEqual(abba(fake_abba(),self.root,7)["passed"],["b4"])
        self.assertEqual(abba(fake_abba(3),self.root,3)["passed"],[])
        for key in ["KI_PAIR","DECODE","exact=1"]:
            with self.assertRaises(ValueError):
                abba(fake_abba().replace(key,"exact=0",1),self.root,7)

    def test_telemetry(self):
        p = self.root/"gpu.csv"
        p.write_text("time, MiB, util, mem, watt, temp, sm, memclk\nt, 20, 40, 20, [N/A], 44, 1000, 600\nt, 40, 60, 20, 120, 47, 1000, 600\n")
        self.assertEqual(telemetry(p)["used_mib"]["peak"],40)
        self.assertEqual(telemetry(p)["gpu_pct"]["median"],50)

    def test_idle_gate(self):
        raw = "GPU-test, NVIDIA A100-PCIE-40GB, 40536, 39800, 580.12, Disabled"
        with patch("host.command",side_effect=[raw,""]):
            self.assertEqual(gpu(0)["uuid"],"GPU-test")
        for card in [raw.replace("A100","4090"),raw.replace("Disabled","Enabled"),
                     raw.replace("39800","30000"),raw.replace("40536","81100"),raw]:
            with patch("host.command",side_effect=[card,"12345"]), self.assertRaises(ValueError):
                gpu(0)

    def test_done_lines(self):
        (self.root/"engine.log").write_text("[time] Done req=#23 finish=length | PP: 512 tok (0 cached, 0.0%) in 0.03s (12345.0 tok/s) | TG: 128 tok in 0.40s (302.0 tok/s) | accept: 3.02 tok/step (28.9%) | TTFT: 0.05s | KV: 1.2%\n")
        engine_stats(self.root)
        self.assertIn("3.02",(self.root/"server-requests.csv").read_text())

    def test_http_modes(self):
        self.assertEqual(len(stages("all")),11)
        for mode in ["q1","b8","b4","b6","mtp4"]:
            args = launch(self.root,"target","draft",mode,11899)
            self.assertEqual("--draft-path" in args,mode.startswith("b"))
            self.assertEqual("--no-spec" in args,mode=="q1")
            self.assertIn("127.0.0.1",args)

    def test_all_phases_and_report(self):
        def fake_probe(args, out, env):
            (out/"engine.log").write_text("fixture")
            if "--plan-only" in args:
                return "prompt_lengths=1 2 3"
            if out.name.startswith("step-"):
                return fake_steps(int(out.name[-1]))
            if out.name=="prefill":
                return "\n".join([f"[T={n}] wall=10.00 ms (600 tok/s) | emb=1 ple=1 hc=1 gdn=1 qsa=1 moe=2 fin=1 lm=1\n"
                                  "  MoE (40x): route=0.2 nvfp4=1.5 shared=0.3" for n in (512,2048,4096,8192)] +
                                 [f"[Verify C={c}, b=8, T={c*8:2d}] graph=10 ms | hc=1 gdn=2 qsa=3 moe(route=1 nvfp4=2 sh=1) lm=1" for c in (1,4,8)])
            return fake_abba(int(args[-1]))

        @contextmanager
        def simulate(*args):
            yield {"used_mib":{"peak":42}}

        def web(*args):
            (args[4]/"engine.log").write_text("fixture")
            return {"rows":[]}
        card = {"uuid":"GPU-fixture","name":"fixture","memory.total":40536,"driver_version":"fixture"}
        cfg = Namespace(bundle=self.root,visits=self.root,full_hash=False,gpu=0,rounds=1,mode="all")
        summary = dict(status="test",warnings=[],phases={})
        with patch.multiple(collect, verify=lambda *a:(self.root,{}), run_probe=fake_probe,
                            gpu=lambda *a:card, inventory=lambda *a:dict(gpu=card,memory={"MemTotal_KiB":256*1024*1024,"MemAvailable_KiB":30000000}),
                            monitor=simulate, serve=web, compare=lambda *a:{}), patch("time.sleep"), patch.dict(os.environ):
            collect.collect(cfg,self.root,summary)
        self.assertEqual(len(summary["phases"]),11)
        self.assertIn("256/256",markdown(summary))
        self.assertIn("b4",markdown(summary))
        self.assertEqual(summary["status"],"完成")

    def test_retest(self):
        @contextmanager
        def simulate(*args):
            yield {"used_mib":{"peak":42}}
        def serve_fixture(rt,model,draft,arm,out,env,rounds,depths,binary,flags):
            (out/"engine.log").write_text("fixture")
            with (out/"requests.jsonl").open("w") as fp:
                for c in (1,2,4):
                    for i in range(c):
                        row=dict(case=f"c{c}",trial=0,worker=i,warmup=False,prompt_sha256="a",prompt_tokens=10,
                                 completion_tokens=2,text_sha256="same",finish_reason="length")
                        if binary:
                            row["generated_ids"]=[1, 3 if out.name=="http-bn16" else 2]
                        print(json.dumps(row),file=fp)
            return {"rows":[]}
        dev=self.root/"dev"
        dev.write_text("test")
        dev.chmod(0o700)
        card={"uuid":"GPU-test","name":"fixture","memory.total":40960,"driver_version":"test"}
        cfg=Namespace(bundle=self.root,visits=self.root,full_hash=False,gpu=0,rounds=1,mode="retest")
        summary=dict(status="test",warnings=[],phases={},mode="retest")
        with patch.multiple(collect, DEV=dev, verify=lambda *a:(self.root,{}), run_probe=lambda *a:"prompt_lengths=1",
                            gpu=lambda *a:card, inventory=lambda *a:dict(gpu=card,memory={"MemTotal_KiB":256*1024*1024,"MemAvailable_KiB":30000000}),
                            monitor=simulate,serve=serve_fixture),patch("time.sleep"),patch.dict(os.environ):
            collect.collect(cfg,self.root,summary)
        self.assertEqual(len(summary["phases"]),10)
        self.assertEqual(len(summary["warnings"]),2)
        self.assertIn("http-bn16 vs http-b8|1|2|4",markdown(summary))

    def test_token_diff(self):
        samples = [dict(case=f"c{c}",trial=0,worker=i,warmup=False,prompt_sha256="a",prompt_tokens=20,
                        generated_ids=[14,16],completion_tokens=2,text_sha256="same",finish_reason="length")
                   for c in (1,2,4) for i in range(c)]
        a, b, d = (self.root/name for name in ("base","trial","diff"))
        def emit(path):
            path.write_text(chr(10).join(map(json.dumps,samples)))
        emit(a)
        samples[-1]["generated_ids"][-1]=17
        emit(b)
        self.assertEqual(compare(a,b,trace=True,report=d,rounds=1)["c4"]["different"],1)
        self.assertEqual(json.loads(d.read_text())[0]["first_token_1based"],2)
        self.assertEqual(compare(a,b)["c4"]["different"],0)
        samples.append(samples[-1])
        emit(b)
        with self.assertRaises(ValueError):
            compare(a,b,trace=True)

    def test_loopback(self):
        # Real loopback + upstream streaming client, with a synthetic service.
        (self.root/"bin").mkdir()
        exe = self.root/"bin/amperegen"
        exe.write_text("#!"+sys.executable+"\n"+textwrap.dedent('''
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
            import json,sys
            def arg(name):
                return sys.argv[sys.argv.index(name)+1]
            class Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps(dict(speculative_algorithm="NONE" if "--no-spec" in sys.argv else "DFLASH",
                        speculative_num_draft_tokens=0 if "--no-spec" in sys.argv else 8,
                        served_model_name=arg("--served-model-name"),context_length=32768,max_running_requests=4,
                        vision=arg("--vision") != "off" if "--vision" in sys.argv else True,
                        trace_generated_ids="--trace-generated-ids" in sys.argv,
                        q4_w13_bn16="--q4-w13-bn16" in sys.argv,q4_compact_verify="--q4-full-verify" not in sys.argv,
                        q4_compact_verify_max_batch=0 if "--q4-full-verify" in sys.argv else 4 if "--q4-compact-verify" in sys.argv else 2)).encode())
                def do_POST(self):
                    body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    self.send_response(200)
                    self.end_headers()
                    for row in [{"choices":[{"delta":{"content":"fixture"}}]},
                                {"choices":[{"finish_reason":"length"}],"usage":{"prompt_tokens":len(body["messages"][0]["content"])//4,"completion_tokens":12,"generated_ids":list(range(12))}}]:
                        self.wfile.write(("data: "+json.dumps(row)+chr(10)*2).encode())
                    self.wfile.write(b"data: [DONE]"+bytes([10,10]))
            ThreadingHTTPServer(("127.0.0.1",int(arg("--port"))),Handler).serve_forever()
        '''))
        exe.chmod(0o700)
        with patch.dict(os.environ, {"no_proxy":"127.0.0.1"}):
            for arm in ("q1","b8"):
                path=self.root/arm
                path.mkdir()
                data=serve(self.root,"model","draft",arm,path,os.environ.copy(),1,arm=="b8",exe,("--q4-compact-verify",) if arm=="b8" else ())
                self.assertEqual(len(data["rows"]),10 if arm=="b8" else 3)
                self.assertNotIn("fixture",(path/"requests.jsonl").read_text())
        result=compare(self.root/"q1/requests.jsonl",self.root/"b8/requests.jsonl",trace=True,rounds=1)
        self.assertEqual(result["c4"],dict(n=4,different=0))


if __name__ == "__main__":
    unittest.main()
