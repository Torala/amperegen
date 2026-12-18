"""Local model and device inventory. No login, driver changes or network downloads."""
from contextlib import contextmanager
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
import resource
import shutil
import subprocess as sp
import tarfile
import tempfile
import threading
import time

from profiles import ROOT, save, expect, telemetry

MODEL = "Qwen4-35B-A3B-NVFP4"
DRAFT = "Qwen4-35B-A3B-DFlash2"
PROBE = ROOT / "probe/build/sm80/amperegen_test"
FILES = {
    "bin/amperegen": "607b79b9ee33dc4b4d58c14794c52665823167a8b1f2a5f84d67202a01b0df02",
    "lib/amperegen/libcublas.so.12": "c49ea4d8b40c51687fc4362bd0c15d54af717b6cd7d675a9e5bb2454a72c2de7",
    "lib/amperegen/libcublasLt.so.12": "79650e326d433b932a6f483df3856ce056f4c718d69f3ee998fdee571b72e241"}
FULL = "amperegen-v0.3.2-linux-x86_64-cu128-full"
MANIFEST = "966930966aac22b2341665f9585fe6fade16d9328f6c56ad453b8a2f74846900"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for data in iter(lambda: fp.read(4 << 20), b""):
            h.update(data)
    return h.hexdigest()


def runtime(bundle):
    dest = bundle / "runtime"
    if not dest.exists():
        dest = ROOT / ".runtime"
        if not dest.exists():
            archive = bundle / "01-runtime" / (FULL + ".tar.gz")
            expect(digest(archive) == "c92032302219d78eb4754c3e53bdca88130a8b73ad13246b462728522910dd62",
                   "Full 运行包损坏或版本不匹配")
            print("临时展开官方运行库和服务端到工具目录，模型保持原位。", flush=True)
            with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                stage = Path(tmp)/"runtime"
                with tarfile.open(archive, "r|gz") as tar:
                    for m in tar:
                        rel = m.name.partition("/")[2]
                        if rel in FILES and m.isfile() and m.name == FULL+"/"+rel:
                            target = stage / rel
                            target.parent.mkdir(parents=True, exist_ok=True)
                            with tar.extractfile(m) as src, target.open("xb") as sink:
                                shutil.copyfileobj(src, sink)
                            target.chmod(0o755)
                expect(all(digest(stage/k) == v for k,v in FILES.items()), "运行库校验失败")
                stage.rename(dest)
    expect(all(digest(dest/k) == v for k,v in FILES.items()), "runtime 不是官方 v0.3.2 Full 原始文件")
    return dest


def verify(bundle, visits, full):
    manifest = bundle / "SHA256SUMS"
    expect(digest(manifest) == MANIFEST, "请指定原始 A100 离线包根目录，SHA256SUMS 不符")
    expect(digest(PROBE) == "f0b39abc36d51ee6ff9a36728e92aeae7cf7515228ffa6502e9c4b8583fb2bd8",
           "探针版本或文件校验错误")
    # Verify config, tokenizer, index and all model sizes even in quick mode.
    snaps = bundle/"05-audit/snapshots.json"
    expect(digest(snaps) == "f504ecd712ae795ce8dfdefbc7a880d1aba7b9ad56e464e49327de6f20432f0b", "模型清单校验失败")
    refs = json.loads(snaps.read_text(encoding="utf-8-sig"))
    for name in [MODEL, DRAFT]:
        for rel, info in refs[name]["files"].items():
            path = bundle/"03-models"/name/rel
            expect(path.stat().st_size == info["size"], f"{path} 大小不符")
            if full or not rel.endswith(".safetensors"):
                expect(digest(path) == info["sha256"], f"{path} 哈希不符")
    expect(len([s for s in visits.read_text(encoding="utf8").splitlines() if s.strip()]) >= 3,
           "请提供至少 3 条提示词")
    rt = runtime(bundle)
    expect(os.access(PROBE, os.X_OK) and os.access(rt/"bin/amperegen", os.X_OK), "Linux 可执行权限不足")
    return rt, dict(models={n: refs[n]["commit"] for n in (MODEL,DRAFT)}, runtime_sha256=FILES,
                    full_weight_hash=full, probe_sha256=digest(PROBE), visits_sha256=digest(visits),
                    source=(ROOT/"probe/REVISION").read_text().strip(), kit=(ROOT/"kit/REVISION").read_text().strip())


def command(*args, optional=False):
    try:
        return sp.run(args, text=True, errors="replace", stdout=sp.PIPE, stderr=sp.PIPE,
                      check=True, timeout=20).stdout.strip()
    except (OSError, sp.SubprocessError) as err:
        if optional:
            return "unavailable"
        raise RuntimeError(f"{args[0]} 读取失败，检查驱动、编号及权限。{err}") from err


def gpu(index, check=True):
    fields = "uuid,name,memory.total,memory.free,driver_version,mig.mode.current"
    raw = command("nvidia-smi", "-i", str(index), "--query-gpu="+fields, "--format=csv,noheader,nounits")
    rows = list(csv.reader(raw.splitlines(), skipinitialspace=True))
    expect(len(rows)==1 and len(rows[0])==6, "无法确定唯一物理卡")
    info = dict(zip(fields.split(","),rows[0]))
    if check:
        expect(info["uuid"].startswith("GPU-") and "A100" in info["name"] and
               39000 <= int(info["memory.total"]) <= 42000, "只允许完整的 A100 40GB")
        expect(info["mig.mode.current"]=="Disabled", "MIG 已启用或状态不明")
        expect(int(info["memory.free"]) >= 35000, "空闲显存不足 35000 MiB")
        apps = command("nvidia-smi","-i",info["uuid"],"--query-compute-apps=pid","--format=csv,noheader")
        expect(not apps, "目标卡有计算任务，不会停止已有进程")
    return info


def memory():
    entries = {}
    for row in Path("/proc/meminfo").read_text().splitlines():
        key, value = row.split(":",1)
        if key in ("MemAvailable","MemTotal","SwapFree","Mlocked"):
            entries[key+"_KiB"] = int(value.split()[0])
    for k in ("memory.current","memory.max"):
        path = Path("/sys/fs/cgroup")/k
        if path.is_file():
            entries[k] = path.read_text().strip()
    return entries


def inventory(out, info):
    cpu = command("lscpu", optional=True)
    (out/"cpu.txt").write_text(cpu+"\n")
    uuid = info["uuid"]
    props = "pci.bus_id,pstate,power.limit,clocks.max.sm,clocks.max.memory,pcie.link.gen.max,pcie.link.width.max"
    # Read-only diagnostic snapshots. Avoid the full process list and environment.
    (out/"gpu-initial.txt").write_text(command("nvidia-smi", "-i", uuid, "-q", "-d",
        "POWER,CLOCK,PERFORMANCE,TEMPERATURE", optional=True)+"\n")
    return dict(gpu=info, properties=command("nvidia-smi","-i",uuid,"--query-gpu="+props,"--format=csv",optional=True),
                topology=command("nvidia-smi","topo","-m",optional=True), memory=memory(),
                os=platform.freedesktop_os_release().get("PRETTY_NAME"), kernel=platform.release(),
                glibc=platform.libc_ver(), cpu_affinity=sorted(os.sched_getaffinity(0)),
                memlock_bytes=resource.getrlimit(resource.RLIMIT_MEMLOCK), python=platform.python_version())


@contextmanager
def child(args, **kwargs):
    p = sp.Popen(args, **kwargs)
    try:
        yield p
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=15)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()


@contextmanager
def monitor(out, uuid, index):
    fields = "timestamp,memory.used,utilization.gpu,utilization.memory,power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory"
    path = out/"gpu.csv"
    done = threading.Event()
    def sample_host():
        with (out/"host.jsonl").open("w") as fp:
            while not done.is_set():
                fp.write(json.dumps(dict(unix=time.time(), load1=os.getloadavg()[0], **memory()))+"\n")
                fp.flush()
                done.wait(1)
    thread = threading.Thread(target=sample_host, daemon=True)
    thread.start()
    stats = {}
    try:
        with path.open("w") as fp, (out/"monitor.log").open("w") as err:
            fp.write("local_time,used_mib,gpu_pct,memory_pct,power_w,temp_c,sm_mhz,mem_mhz\n")
            fp.flush()
            with child(["nvidia-smi","-i",uuid,"--query-gpu="+fields,
                        "--format=csv,noheader,nounits","-lms","500"],stdout=fp,stderr=err) as mon:
                time.sleep(.3)
                expect(mon.poll() is None, "nvidia-smi 采样失败，见 monitor.log")
                # PCIe sampler may be unsupported by some drivers. Keep that log
                # separate from required SM, power and VRAM samples.
                with (out/"pcie.log").open("w") as pcie, child(
                        ["nvidia-smi","dmon","-i",str(index),"-s","t","-d","1","-o","T"],
                        stdout=pcie,stderr=sp.STDOUT):
                    yield stats
                expect(mon.poll() is None, "监控提前结束")
    finally:
        done.set()
        thread.join(timeout=3)
    stats.update(telemetry(path))
    (out/"gpu-final.txt").write_text(command("nvidia-smi","-i",uuid,"-q","-d",
        "POWER,CLOCK,PERFORMANCE,TEMPERATURE",optional=True)+"\n")
    save(out/"gpu.json", stats)
