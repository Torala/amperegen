"""Offline Pi merge check and two sequential loopback generations on an idle A100."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from urllib.request import build_opener, ProxyHandler, Request

from host import MODEL, child, digest, gpu, memory, runtime, monitor
from profiles import ROOT, expect, save
from serving import owns_port

BASE = ROOT.parent if (ROOT/'probe').is_dir() else ROOT.parents[1]
EXE = BASE/'build/sm80/amperegen'


def run(name, folder, cmd, env, adapter, card, index):
    folder.mkdir()
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    args = cmd + ['--host', '127.0.0.1', '--port', str(port), '--served-model-name', MODEL,
                  '--context-length', '4096', '--chunked-prefill-size', '1024', '--max-running-requests', '1',
                  '--kv-pool-gb', '1', '--no-spec', '--no-prefix-cache', '--no-auto-truncate',
                  '--vision', 'off', '--dense-fp8', 'off', '--ple-offload', 'cpu', '--embed-offload', 'gpu']
    if name == 'pi':
        args += adapter
    save(folder/'command.json', args)
    opener = build_opener(ProxyHandler({}))
    with monitor(folder, card['uuid'], index), (folder/'engine.log').open('wb') as log, child(
            args, cwd=folder, env=env, stdout=log, stderr=log) as proc:
        started = time.monotonic()
        while not owns_port(proc.pid, port):
            expect(proc.poll() is None, '启动失败，检查 engine.log')
            expect(time.monotonic() - started < 900, '启动超过 900 秒')
            time.sleep(.5)
        ready = time.monotonic() - started

        def request(path, data=None):
            expect(proc.poll() is None and owns_port(proc.pid, port), '端口归属错误或进程退出')
            req = Request(f'http://127.0.0.1:{port}'+path, data, {'Content-Type': 'application/json'})
            with opener.open(req, timeout=300) as resp:
                return json.load(resp)

        info = request('/get_server_info')
        save(folder/'server.json', info)
        expect(info['vision'] is False and info['served_model_name'] == MODEL and info['speculative_algorithm'] == 'NONE' and
               info['lora_projections'] == (40 if name == 'pi' else 0) and
               info['lora_scale'] == (1 if name == 'pi' else 0), '服务配置不匹配')
        if name == 'pi':
            expect(b'[lora] loaded projections=40 rank=32 multiplier=2 ' in (folder/'engine.log').read_bytes(),
                   '未发现预期的 Pi 加载记录')
        results = []
        for i, prompt in enumerate(['What is 19 + 23? Answer with only the number.',
                                    'Write a Python function add(a, b) that returns their sum. Only output code.']):
            payload = dict(model=MODEL, messages=[dict(role='user', content=prompt)],
                           temperature=0, max_tokens=256, enable_thinking=False, stream=False)
            save(folder/f'prompt-{i}.json', payload)
            start = time.monotonic()
            result = request('/v1/chat/completions', json.dumps(payload).encode())
            elapsed = time.monotonic() - start
            save(folder/f'response-{i}.json', result)
            choice = result['choices'][0]
            answer = (choice['message'].get('content') or '').strip()
            usage = result['usage']
            expect(answer and usage['completion_tokens'] > 0 and usage['prompt_tokens'] > 0 and
                   choice['finish_reason'] == 'stop', '答案为空、被截断或 token 计数异常')
            if not i:
                expect(answer.rstrip('.') == '42', '算术答案或格式不符，请人工检查')
            results.append(dict(answer=answer, seconds=elapsed, usage=usage))
        return dict(startup_s=ready, responses=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--adapter', type=Path, default=BASE/'adapters/pi')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check-only', action='store_true')
    action.add_argument('--gpu', type=int)
    args = parser.parse_args()
    bundle, adapter = args.bundle.resolve(), args.adapter.resolve()
    rt = runtime(bundle)
    env = dict(os.environ, LD_LIBRARY_PATH=str(rt/'lib/amperegen'))
    cmd = [str(EXE), '--model-path', str(bundle/'03-models'/MODEL)]
    flags = ['--lora-path', str(adapter), '--lora-scale', '1']
    root = ROOT/'results'
    root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='pi-', dir=root))
    print(out, flush=True)
    summary = dict(exe=digest(EXE), weights=digest(adapter/'adapter_model.safetensors'),
                   config=digest(adapter/'adapter_config.json'), status='checking')
    try:
        with (out/'check.log').open('wb') as log:
            subprocess.run(cmd+flags+['--check-lora'], env=env, check=True, timeout=600, stdout=log, stderr=log)
        print((out/'check.log').read_text(), flush=True)
        summary['status'] = 'CPU_CHECK_ONLY'
        if args.check_only:
            return
        for name in ['base', 'pi']:
            card = gpu(args.gpu)
            if 'gpu' in summary:
                expect(card['uuid'] == summary['gpu']['uuid'], 'GPU 已改变')
            summary['gpu'] = card
            mem = memory()
            expect(mem['MemTotal_KiB'] >= 128*1024**2, '目标服务器物理内存不足 128 GiB')
            expect(mem['MemAvailable_KiB'] >= 24*1024**2, '主机可用内存不足 24 GiB')
            if mem.get('memory.max', '').isdigit():
                expect(int(mem['memory.max'])-int(mem['memory.current']) >= 24*1024**3, '容器剩余内存不足')
            env['CUDA_VISIBLE_DEVICES'] = card['uuid']
            print(name, flush=True)
            summary[name] = run(name, out/name, cmd, env, flags, card, args.gpu)
        summary['status'] = 'GENERATED_BOTH'
    except Exception as exc:
        summary.update(status='FAILED', error=str(exc))
        raise
    finally:
        save(out/'summary.json', summary)
        print(summary['status'], out/'summary.json', flush=True)


if __name__ == '__main__':
    main()
