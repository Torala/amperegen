#include "loader/qwen4_lora.hpp"
#include "scheduler/scheduler.hpp"
#include "server/http_server.hpp"
#include "server/tokenizer.hpp"
#include "weights/weight_backend.hpp"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
amperegen::HttpServer* g_server = nullptr;
void on_signal(int) {
    if (g_server) g_server->stop();
}
} // namespace

int main(int argc, char** argv) {
    amperegen::EngineConfig cfg;
    std::string host = "0.0.0.0";
    int port = 8000;
    bool check_lora = false, scale_set = false;
    bool explicit_served_name = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model-path" || a == "--model") && i + 1 < argc) cfg.model_dir = argv[++i];
        else if (a == "--draft-path" && i + 1 < argc) { cfg.draft_dir = argv[++i]; cfg.explicit_draft_dir = true; }
        else if (a == "--served-model-name" && i + 1 < argc) { cfg.served_model_name = argv[++i]; explicit_served_name = true; }
        else if (a == "--weight-backend" && i + 1 < argc) cfg.weight_backend = argv[++i];
        else if (a == "--list-weight-backends") {
            printf("Compiled curated weight plugins:\n");
            for (const auto* b : amperegen::WeightRegistry::all()) {
                printf("  %-14s %s\n", b->id(), b->description());
            }
            return 0;
        }
        else if (a == "--list-gpus") {
            return amperegen::print_identified_gpus(stdout);
        }
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = atoi(argv[++i]);
        else if (a == "--context-length" && i + 1 < argc) cfg.context_length = atoi(argv[++i]);
        else if (a == "--max-running-requests" && i + 1 < argc) { cfg.max_running_requests = atoi(argv[++i]); cfg.explicit_max_running = true; }
        else if (a == "--chunked-prefill-size" && i + 1 < argc) { cfg.chunked_prefill_size = atoi(argv[++i]); cfg.explicit_chunk_size = true; }
        else if (a == "--block-size" && i + 1 < argc) { cfg.block_size = atoi(argv[++i]); cfg.explicit_block_size = true; }
        else if (a == "--ple-offload" && i + 1 < argc) cfg.ple_offload = argv[++i];
        else if (a == "--muse-nvfp4-dequant") cfg.muse_nvfp4_bf16_dequant = true;
        else if (a == "--embed-offload" && i + 1 < argc) cfg.embed_offload = argv[++i];
        else if (a == "--check-lora") check_lora = true;
        else if (a == "--lora-path") {
            if (++i >= argc || !*argv[i] || argv[i][0] == '-' || !cfg.lora_path.empty()) {
                fprintf(stderr, "Expected one --lora-path DIR\n");
                return 2;
            }
            cfg.lora_path = argv[i];
        } else if (a == "--lora-scale") {
            char* end = nullptr;
            if (++i >= argc) return 2;
            cfg.lora_scale = std::strtof(argv[i], &end);
            if (*end || !(cfg.lora_scale > 0) || !std::isfinite(cfg.lora_scale)) {
                fprintf(stderr, "Expected a positive finite --lora-scale\n");
                return 2;
            }
            scale_set = true;
        }
        else if (a == "--dense-fp8") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cfg.dense_fp8 = argv[++i];
            } else {
                cfg.dense_fp8 = "on";
            }
        }
        else if (a == "--vision") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cfg.vision_mode = argv[++i];
            } else {
                cfg.vision_mode = "on";
            }
        }
        else if (a == "--no-vision") cfg.vision_mode = "off";
        else if (a == "--vision-max-pixels" && i + 1 < argc) cfg.vision_max_pixels = atoi(argv[++i]);
        else if (a == "--kv-pool-gb" && i + 1 < argc) {
            std::string v = argv[++i];
            if (v == "auto" || atof(v.c_str()) <= 0.0) {
                cfg.kv_pool_bytes = 0;
                cfg.explicit_kv_pool = false;
            } else {
                cfg.kv_pool_bytes = (size_t)(atof(v.c_str()) * 1024.0 * 1024.0 * 1024.0);
                cfg.explicit_kv_pool = true;
            }
        }
        else if (a == "--prefix-cache-slots" && i + 1 < argc) { cfg.prefix_cache_slots = atoi(argv[++i]); cfg.explicit_prefix_cache = true; }
        else if (a == "--no-prefix-cache") { cfg.prefix_cache_slots = 0; cfg.explicit_prefix_cache = true; }
        else if (a == "--decode-log-interval" && i + 1 < argc) cfg.decode_log_interval = atoi(argv[++i]);
        else if (a == "--no-spec") cfg.enable_dflash = false;
        else if (a == "--draft-bf16") cfg.draft_fp8 = false;
        else if (a == "--bf16-lm-draft") cfg.fp8_lm_draft = false;
        else if (a == "--no-cuda-graph") cfg.enable_cuda_graph = false;
        else if (a == "--q4-compact-verify") { cfg.q4_compact_verify = true; cfg.q4_compact_verify_max_batch = 4; }
        else if (a == "--q4-full-verify") { cfg.q4_compact_verify = false; cfg.q4_compact_verify_max_batch = 0; }
        else if (a == "--q4-w13-bn16") cfg.q4_narrow_w13 = true;
        else if (a == "--trace-generated-ids") cfg.trace_generated_ids = true;
        else if (a == "--no-auto-truncate") cfg.allow_auto_truncate = false;
        else if (a == "-h" || a == "--help") {
            printf("amperegen — Bare-metal C++20/CUDA inference engine (sm_80+: Qwen4-35B-A3B-NVFP4, Muse-Glimmer-1.5-30B, Qwen3.8-27B + DFlash2, Inkling-2-Mini)\n"
                   "Options:\n"
                   "  --model-path PATH           Target checkpoint (auto-detects Muse-Glimmer-1.5, Qwen4, Inkling-2-Mini, or Qwen3.8; default: %s)\n"
                   "  --draft-path PATH           DFlash2 draft checkpoint (Qwen3.8 default: %s; optional for Qwen4 / Muse-Glimmer-1.5)\n"
                   "  --served-model-name NAME    Model name in API (default: basename of --model-path)\n"
                   "  --weight-backend ID         Curated Qwen3.8 weight plugin: auto | %s (default: auto)\n"
                   "  --ple-offload MODE          Qwen4 PLE n-gram table placement: auto | gpu | cpu (default: auto; GPU on >=56GB, pinned host on <56GB)\n"
                   "  --embed-offload MODE        Qwen4 embed_tokens placement: auto | gpu | cpu (default: auto; GPU on >=28GB, pinned host on <28GB)\n"
                   "  --lora-path DIR             Merge Qwen4 Pi PEFT FP32 Q/K/V/O at startup\n"
                   "  --lora-scale X              Multiply alpha/r by X (default 1)\n"
                   "  --check-lora                CPU merge check only, no inference\n"
                   "  --dense-fp8 [MODE]          Qwen4 load-time FP8 E4M3 dense linears: auto | on | full | off (default: auto = on for <28GB GPUs)\n"
                   "  --muse-nvfp4-dequant        MuseGlimmer NVFP4: force host BF16 dequant fallback instead of packed NVFP4\n"
                   "  --vision [MODE]             ViT vision encoder (Qwen4 ~0.89 GB, MuseGlimmer ~1.75 GB): auto | on | off (default: auto = on on >=26GB GPUs)\n"
                   "  --no-vision                 Disable vision encoder\n"
                   "  --vision-max-pixels N       Max resized pixels per image (default: 4194304 = 2048x2048)\n"
                   "  --list-weight-backends      List compiled curated weight plugins and exit\n"
                   "  --list-gpus                 List identified CUDA GPUs and exit\n"
                   "  --host HOST --port PORT     Bind address (default: 0.0.0.0:8000)\n"
                   "  --context-length N          Max sequence length (default: 200000)\n"
                   "  --max-running-requests N    Max concurrent requests (default: 16 on >=48GB, 4 on <48GB)\n"
                   "  --chunked-prefill-size N    Prefill chunk size (default: 8192 on >=48GB, 2048 on <48GB)\n"
                   "  --block-size N              Speculative block size (Qwen4 MTP: 2..8 default 4; Qwen4/Qwen3.8/Inkling2: 2..8; MuseGlimmer DFlash2: 2..16 default 16)\n"
                   "  --kv-pool-gb GB|auto        FP8 KV cache pool size in GB (supports decimals or 'auto'; default: 18 on >=48GB, auto on <48GB)\n"
                   "  --prefix-cache-slots N      Hybrid prefix cache slots in VRAM (default: 24 on >=48GB, 4 on <48GB, 0=off)\n"
                   "  --q4-compact-verify         Enable compact Qwen4 greedy verify at B=2/3/4 (default only B=2)\n"
                   "  --q4-full-verify            Keep the configured Qwen4 verify width at every batch size\n"
                   "  --q4-w13-bn16              Test 128-thread Qwen4 small-batch grouped MoE W13\n"
                   "  --trace-generated-ids       Loopback-only diagnostic output in stream usage\n"
                   "  --no-spec                   Disable speculative decoding\n"
                   "  --draft-bf16                Keep draft weights in BF16 instead of FP8\n"
                   "  --bf16-lm-draft             Use BF16 lm_head for draft instead of FP8\n"
                   "  --no-cuda-graph             Disable CUDA graphs\n",
                   cfg.model_dir.c_str(), cfg.draft_dir.c_str(),
                   amperegen::WeightRegistry::compiled_ids_string().c_str());
            return 0;
        }
    }

    if (cfg.trace_generated_ids && host != "127.0.0.1") {
        fprintf(stderr, "--trace-generated-ids requires --host 127.0.0.1\n");
        return 2;
    }
    if (!explicit_served_name) {
        std::string p = cfg.model_dir;
        while (p.size() > 1 && (p.back() == '/' || p.back() == '\\')) p.pop_back();
        size_t sl = p.find_last_of("/\\");
        std::string base = (sl == std::string::npos) ? p : p.substr(sl + 1);
        if (!base.empty() && base != "." && base != "..") {
            cfg.served_model_name = base;
        }
    }

    try {
        if ((check_lora || scale_set) && cfg.lora_path.empty())
            throw std::runtime_error("--lora-path required");
        if (check_lora) {
            amperegen::SafetensorsShards base;
            base.open_dir(cfg.model_dir);
            amperegen::Qwen4Lora(base, cfg.lora_path, cfg.lora_scale).check(base);
            return 0;
        }
        amperegen::NativeTokenizer tok;
        {
            auto t0 = std::chrono::steady_clock::now();
            std::string err;
            if (!tok.load_from_model_dir(cfg.model_dir, &err)) {
                throw std::runtime_error("Failed to load native tokenizer from " + cfg.model_dir + ": " + err);
            }
            double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr,
                    "[tokenizer] Loaded native C++20 tokenizer (PCRE2 + utf8proc + minja): "
                    "%zu vocab, %zu merges, %zu added, chat_template=%s in %.1f ms\n",
                    tok.vocab_size(), tok.merge_count(), tok.added_token_count(),
                    tok.has_chat_template() ? "yes" : "no", ms);
        }

        amperegen::Scheduler sched;
        sched.init(cfg);
        sched.start();

        amperegen::HttpServer server(sched, tok, host, port);
        g_server = &server;
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);

        server.serve();

        fprintf(stderr, "[main] Shutting down...\n");
        sched.stop();
    } catch (const std::exception& e) {
        fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }
    return 0;
}
