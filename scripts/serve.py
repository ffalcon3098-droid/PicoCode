#!/usr/bin/env python3
"""
PicoCode Hardware-Aware Local Coding LLM Server & Benchmark Runner.

Runs frontier MoE & dense coding models (Inkling 2 Mini, Qwen3-Coder-30B-A3B,
Qwen2.5-Coder-7B) smoothly on 4-6 GB VRAM + 32 GB RAM consumer PCs via official
llama.cpp (Vulkan or CUDA) with smart GPU+RAM MoE expert offloading, KV-cache
quantization, optional DSpark speculative decoding, and multimodal vision.

Exposes an OpenAI-compatible API at http://127.0.0.1:8080/v1 ready for
VS Code (Continue, Cline, Roo Code), OpenCode, and PicoCode Web Studio.

Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_REGISTRY = REPO_ROOT / "configs" / "models_registry.json"
ENGINE_DIR = REPO_ROOT / "engine"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import probe_hardware  # noqa: E402


def configure_utf8() -> None:
    for name in ("stdout", "stderr"):
        st = getattr(sys, name, None)
        if st is not None and hasattr(st, "reconfigure"):
            try:
                st.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def load_registry(path: pathlib.Path = DEFAULT_REGISTRY) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_path(rel_or_abs: str) -> pathlib.Path:
    p = pathlib.Path(rel_or_abs)
    return p if p.is_absolute() else (REPO_ROOT / p)


def find_llama_server(preferred_backend: str = "vulkan") -> pathlib.Path | None:
    """Locate prebuilt llama-server.exe in engine/ or system PATH."""
    order = ["llama-cuda", "llama-vulkan"] if preferred_backend == "cuda" else ["llama-vulkan", "llama-cuda"]
    for sub in order:
        cand = ENGINE_DIR / sub / ("llama-server.exe" if os.name == "nt" else "llama-server")
        if cand.exists():
            return cand
    found = shutil.which("llama-server.exe") or shutil.which("llama-server")
    return pathlib.Path(found) if found else None


def resolve_model_file(model_cfg: dict[str, Any], reg: dict[str, Any], allow_missing: bool = False) -> pathlib.Path | None:
    files_map = reg["files"]
    primary = resolve_path(files_map[model_cfg["model_file"]]["path"])
    if primary.exists():
        return primary
    compact_key = model_cfg.get("compact_file")
    if compact_key and compact_key in files_map:
        compact = resolve_path(files_map[compact_key]["path"])
        if compact.exists():
            return compact
    return primary if allow_missing else None


def pick_installed_model(reg: dict[str, Any], requested: str | None = None) -> str:
    models = reg["models"]
    if requested and requested in models:
        return requested
    for mid in ("inkling2-mini", "qwen3-coder-30b", "qwen25-coder-7b"):
        if mid in models and resolve_model_file(models[mid], reg, allow_missing=False) is not None:
            return mid
    return "inkling2-mini"


def compute_optimal_threads(cpu_threads: int) -> int:
    """Pick physical-core count to maximize DDR4/DDR5 MoE bandwidth without SMT contention."""
    if cpu_threads <= 4:
        return max(2, cpu_threads - 1)
    if cpu_threads <= 8:
        return max(4, cpu_threads // 2)
    # Benchmarked on Ryzen 5 5500 (6C/12T): physical cores (6) beats 8/10 SMT threads by ~9%
    return max(6, cpu_threads // 2)


def compute_hybrid_cpu_moe(
    mcfg: dict[str, Any],
    vram_gib: float,
    live_free_gib: float | None,
    chosen_ctx: int,
    kv_type: str = "q8_0",
) -> tuple[int | None, int]:
    """Compute optimal `--n-cpu-moe N` (layers kept on CPU) from live free VRAM.

    Returns (n_cpu_moe_or_None_for_all_cpu, gpu_moe_layers).
    Measured on RX 5600 XT 6GB (Qwen3-Coder-30B-A3B IQ4_XS):
      - Base (attention + 32K q8_0 KV): ~2520 MiB VRAM
      - Each MoE expert layer moved from CPU -> GDDR6: ~305 MiB VRAM
      - Safety margin: 650 MiB to guarantee zero WDDM Shared VRAM thrashing.
    """
    total_layers = int(mcfg.get("total_layers") or 0)
    layer_mib = int(mcfg.get("moe_layer_mib") or 305)
    if total_layers <= 0 or layer_mib <= 0:
        return None, 0

    # Estimate available VRAM budget in MiB
    avail_gib = float(live_free_gib) if live_free_gib is not None else max(0.0, vram_gib - 1.35)
    avail_mib = avail_gib * 1024.0

    base_32k_q8 = float(mcfg.get("base_gpu_mib_32k_q8") or 2520)
    # KV cache scales linearly with ctx and by quantization (q4_0 ~0.55x, q8_0 1.0x, f16 ~2.0x)
    kv_32k_q8 = float(mcfg.get("kv_32k_q8_mib") or 1200.0)
    kv_factor = {"q4_0": 0.55, "q8_0": 1.0, "f16": 2.0}.get(kv_type, 1.0)
    kv_scale = (chosen_ctx / 32768.0) * kv_factor
    base_mib = (base_32k_q8 - kv_32k_q8) + kv_32k_q8 * kv_scale
    safety_margin_mib = 650.0 if vram_gib <= 8.5 else 1024.0

    headroom = avail_mib - base_mib - safety_margin_mib
    if headroom < layer_mib:
        return None, 0

    max_cap = 6 if vram_gib <= 6.8 else total_layers
    gpu_layers = max(0, min(max_cap, int(headroom // layer_mib)))
    if gpu_layers <= 0:
        return None, 0
    n_cpu = max(0, total_layers - gpu_layers)
    return n_cpu, gpu_layers


def build_server_command(
    model_id: str,
    hw: dict[str, Any],
    reg: dict[str, Any],
    *,
    server_exe: pathlib.Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_size: int | None = None,
    threads: int | None = None,
    flash_attn: str = "auto",
    kv_type: str = "q8_0",
    use_draft: bool = True,
    use_ngram: bool = True,
    use_vision: bool = True,
    n_gpu_layers: int | None = None,
    reasoning_budget: int | None = None,
    fast_start: bool = False,
    allow_missing_files: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """
    Build hardware-tuned llama-server command line & human-readable tuning plan.
    Pure & testable across 4GB/6GB/8GB/16GB+ VRAM and Vulkan/CUDA profiles.
    """
    if model_id not in reg["models"]:
        raise ValueError(f"Unknown model id: {model_id}")

    mcfg = reg["models"][model_id]
    files_map = reg["files"]
    model_path = resolve_model_file(mcfg, reg, allow_missing=allow_missing_files)
    if model_path is None:
        expected = files_map[mcfg["model_file"]]["path"]
        raise FileNotFoundError(f"Model file not found: {expected}")

    exe_str = str(server_exe or find_llama_server(hw.get("backend", "vulkan")) or "llama-server")
    vram_gib = float(hw.get("vram_total_gib", 6.0))
    live_free = hw.get("live_free_ded_gib")
    cpu_threads = int(hw.get("cpu_threads", 8))
    backend = str(hw.get("backend", "vulkan")).lower()
    arch = mcfg.get("arch", "dense_small")
    defaults = mcfg.get("defaults", {})

    # 1. Determine context window based on VRAM class & live free VRAM headroom
    if ctx_size is not None:
        chosen_ctx = int(ctx_size)
    elif vram_gib <= 4.5:
        chosen_ctx = int(defaults.get("ctx_size_4gb", 8192))
    elif vram_gib <= 6.8:
        chosen_ctx = int(defaults.get("ctx_size_6gb", 16384))
    elif vram_gib <= 9.0:
        # Keep 8 GB cards at <=32K by default so more MoE layers stay resident in GDDR6
        chosen_ctx = min(int(defaults.get("ctx_size_8gb", 32768)), 32768)
    else:
        chosen_ctx = int(defaults.get("ctx_size_8gb", 32768))

    # Guard against WDDM Shared VRAM thrashing when browser/desktop eats VRAM
    live_warning = None
    if live_free is not None and vram_gib <= 6.8 and float(live_free) < 3.6:
        capped = min(chosen_ctx, 8192)
        if capped < chosen_ctx:
            live_warning = (
                f"Live free VRAM is low ({live_free:.2f} GiB) — capped context "
                f"{chosen_ctx} -> {capped} to avoid WDDM Shared VRAM thrashing."
            )
            chosen_ctx = capped
    elif live_free is not None and vram_gib <= 9.0 and float(live_free) < 4.5:
        capped = min(chosen_ctx, 16384)
        if capped < chosen_ctx:
            live_warning = (
                f"Live free VRAM is low ({live_free:.2f} GiB on {vram_gib:.0f} GB GPU) — capped context "
                f"{chosen_ctx} -> {capped} to avoid WDDM Shared VRAM thrashing."
            )
            chosen_ctx = capped

    # 2. GPU offloading & adaptive hybrid MoE routed-expert CPU/GPU routing
    ngl = n_gpu_layers
    moe_cpu_offload = False
    moe_n_cpu: int | None = None
    gpu_moe_layers = 0
    moe_override = None
    if arch in ("moe", "moe_looped"):
        # Full MoE weights (~15-16 GiB) fit on GPU only with 20+ GiB VRAM
        if vram_gib < 20.0:
            mode_moe = mcfg.get("moe_cpu_mode", "cpu_moe")
            if mode_moe == "hybrid_moe":
                n_cpu_opt, gpu_l = compute_hybrid_cpu_moe(mcfg, vram_gib, live_free, chosen_ctx, kv_type=kv_type)
                if n_cpu_opt is not None and gpu_l > 0:
                    moe_n_cpu = n_cpu_opt
                    gpu_moe_layers = gpu_l
                else:
                    moe_cpu_offload = True
            elif mode_moe == "cpu_moe":
                moe_cpu_offload = True
            else:
                moe_override = mcfg.get("moe_cpu_regex", r"\.ffn_.*_exps\.=CPU")
            ngl = 99 if ngl is None else ngl
        else:
            ngl = 99 if ngl is None else ngl
    else:
        # Dense 7B model (~4.36 GiB): guard against WDDM Shared VRAM thrashing when desktop eats >1.2 GiB
        if ngl is None:
            if vram_gib < 5.5:
                ngl = 18
            elif vram_gib <= 6.8 and live_free is not None and float(live_free) < 4.8:
                # Benchmarked live on RX 5600 XT 6GB with browser open: ngl=20 beats ngl=99 by +60% tg
                ngl = 20
            else:
                ngl = 99

    # 3. Flash attention, KV quantization & batching (RDNA1/Vulkan TDR & legacy Pascal CUDA safety)
    fa_mode = flash_attn.lower()
    if fa_mode == "auto":
        cc = hw.get("compute_cap")
        if backend == "cuda" and cc is not None and float(cc) < 7.0:
            fa_mode = "off"
        else:
            fa_mode = "on"

    # Keep ubatch moderate on Vulkan unless model explicitly verified at higher batch (e.g. Qwen3-Coder 2048/512)
    batch_size = int(mcfg.get("batch_size_override") or (512 if (backend == "vulkan" or vram_gib <= 6.8) else 1024))
    ubatch_size = int(mcfg.get("ubatch_size_override") or (256 if (backend == "vulkan" or vram_gib <= 6.8) else 512))
    chosen_threads = int(threads) if threads else compute_optimal_threads(cpu_threads)
    batch_threads = cpu_threads if arch in ("moe", "moe_looped") else min(cpu_threads, max(chosen_threads, cpu_threads - 1))

    cmd = [
        exe_str,
        "-m", str(model_path),
        "--alias", model_id,
        "--host", host,
        "--port", str(port),
        "-np", "1",
        "-c", str(chosen_ctx),
        "-ngl", str(ngl),
        "-t", str(chosen_threads),
        "-tb", str(batch_threads),
        "-b", str(batch_size),
        "-ub", str(ubatch_size),
        "-ctk", kv_type,
        "-fa", fa_mode,
        "-fit", "off",
        "--poll", "100",
        "--jinja",
        "--metrics",
    ]
    if fast_start:
        # Use OS mmap + skip warmup for faster cold start without disabling CPU weight repacking
        cmd += ["--no-warmup", "-lm", "mmap"]
    # KV-shift cache reuse helps pure attention models (skip on hybrid SWA/ShortConv looped arch)
    if arch != "moe_looped":
        cmd += ["--cache-reuse", "256"]

    # Apply per-model recommended server-side sampling defaults from registry
    if defaults.get("temp") is not None:
        cmd += ["--temp", str(defaults["temp"])]
    if defaults.get("top_p") is not None:
        cmd += ["--top-p", str(defaults["top_p"])]
    if defaults.get("min_p") is not None:
        cmd += ["--min-p", str(defaults["min_p"])]

    if fa_mode != "off":
        cmd += ["-ctv", kv_type]

    if moe_n_cpu is not None:
        cmd += ["--n-cpu-moe", str(moe_n_cpu), "--no-op-offload"]
    elif moe_cpu_offload:
        cmd += ["--cpu-moe", "--no-op-offload"]
    elif moe_override:
        cmd += ["-ot", moe_override, "--no-op-offload"]
    elif arch == "dense_small" and ngl is not None and ngl < 29:
        cmd += ["--no-op-offload"]

    # 4. Optional DSpark / Draft model OR zero-VRAM lossless ngram-mod speculative decoding
    # Disable VRAM-heavy DSpark / mmproj automatically when live free VRAM is critically tight (<3.2 GiB)
    has_aux_vram = (vram_gib >= 5.0) and (live_free is None or float(live_free) >= 3.2)
    draft_active = None
    spec_active = None
    draft_key = mcfg.get("draft_file")
    if use_draft and draft_key and draft_key in files_map and has_aux_vram:
        dpath = resolve_path(files_map[draft_key]["path"])
        if dpath.exists() or allow_missing_files:
            spec_type = mcfg.get("draft_spec_type")
            if spec_type:
                cmd += ["--spec-type", str(spec_type)]
                spec_active = str(spec_type)
            cmd += ["-md", str(dpath), "-ngld", "99", "-ctkd", "q8_0", "-ctvd", "q8_0"]
            if mcfg.get("draft_n_max"):
                cmd += ["--spec-draft-n-max", str(mcfg["draft_n_max"])]
            draft_active = str(dpath)

    if not draft_active and use_ngram and mcfg.get("spec_type_default"):
        spec_active = str(mcfg["spec_type_default"])
        cmd += ["--spec-type", spec_active]

    if (moe_n_cpu is not None or moe_cpu_offload or moe_override) and not draft_active:
        cmd += ["--no-host"]

    # Empirically benchmarked on 32GB RAM + Ryzen 5 5500 + RX 5600 XT:
    # Qwen3-Coder-30B-A3B CPU-MoE with `--load-mode none` jumps +18.1% pp (82.5 -> 97.45 t/s) & +3.4% tg (19.57 -> 20.24 t/s).
    # Only enable `--load-mode none` when enough *available* physical RAM exists so we never OOM-crash under browser/IDE load.
    ram_gib = float(hw.get("ram_total_gib") or 0.0)
    ram_avail = hw.get("ram_avail_gib")
    has_ram_headroom = (ram_avail is None) or (float(ram_avail) >= 18.5)
    if not fast_start and arch == "moe" and (moe_n_cpu is not None or moe_cpu_offload or moe_override) and ram_gib >= 28.0 and has_ram_headroom:
        cmd += ["--load-mode", "none"]

    eff_rb = reasoning_budget if reasoning_budget is not None else defaults.get("reasoning_budget")
    if eff_rb is not None:
        cmd += ["--reasoning-budget", str(int(eff_rb))]
    if arch == "moe_looped":
        cmd += ["--no-reasoning-preserve"]

    # 5. Optional Vision projector (mmproj)
    vision_active = None
    mm_key = mcfg.get("mmproj_file")
    if use_vision and mm_key and mm_key in files_map and has_aux_vram:
        mpath = resolve_path(files_map[mm_key]["path"])
        if mpath.exists() or allow_missing_files:
            cmd += ["--mmproj", str(mpath)]
            vision_active = str(mpath)

    moe_desc = (
        f"--n-cpu-moe {moe_n_cpu} ({gpu_moe_layers} GPU MoE)"
        if moe_n_cpu is not None
        else ("--cpu-moe" if moe_cpu_offload else moe_override)
    )
    plan = {
        "model_id": model_id,
        "label": mcfg["label"],
        "arch": arch,
        "model_path": str(model_path),
        "backend": backend,
        "gpu_name": hw.get("gpu_name", "Unknown"),
        "vram_total_gib": vram_gib,
        "live_free_ded_gib": live_free,
        "ctx_size": chosen_ctx,
        "n_gpu_layers": ngl,
        "moe_cpu_override": moe_desc,
        "gpu_moe_layers": gpu_moe_layers,
        "threads": chosen_threads,
        "batch_size": batch_size,
        "ubatch_size": ubatch_size,
        "flash_attn": fa_mode,
        "kv_cache": kv_type,
        "spec_type": spec_active,
        "cache_reuse": 256 if arch != "moe_looped" else 0,
        "fast_start": fast_start,
        "draft_model": draft_active,
        "mmproj_model": vision_active,
        "api_base": f"http://{host}:{port}/v1",
        "warning": live_warning,
    }
    return cmd, plan


def wait_for_health(host: str, port: int, proc: subprocess.Popen[str], timeout_s: float = 180.0) -> bool:
    url = f"http://{host}:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if data.get("status") == "ok":
                        return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def run_benchmark(cmd: list[str], plan: dict[str, Any], host: str, port: int, max_tokens: int = 192) -> int:
    """Launch llama-server, run a real coding prompt, measure tok/s + peak VRAM, and shut down."""
    print(f"\n[PicoCode Bench] Model: {plan['label']}")
    print(f"[PicoCode Bench] GPU: {plan['gpu_name']} ({plan['backend'].upper()}, {plan['vram_total_gib']:.1f} GiB) | ctx={plan['ctx_size']} | fa={plan['flash_attn']} | draft={'ON' if plan['draft_model'] else 'OFF'} | vision={'ON' if plan['mmproj_model'] else 'OFF'}")
    print(f"[PicoCode Bench] Komut: {' '.join(cmd)}\n")

    peak_ded = 0.0
    peak_shr = 0.0
    stop_mon = threading.Event()

    def _vram_monitor() -> None:
        nonlocal peak_ded, peak_shr
        while not stop_mon.is_set():
            d, s = probe_hardware.probe_live_vram_mib()
            if d is not None and d > peak_ded:
                peak_ded = d
            if s is not None and s > peak_shr:
                peak_shr = s
            stop_mon.wait(0.8)

    mon_thread = threading.Thread(target=_vram_monitor, daemon=True)
    mon_thread.start()

    t_start = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    log_lines: list[str] = []

    def _drain() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            log_lines.append(line.rstrip())
            if any(k in line for k in ("error", "failed", "loaded", "Vulkan", "offloaded", "draft", "mmproj", "listening")):
                print(f"  [llama] {line.rstrip()}")

    drain_thread = threading.Thread(target=_drain, daemon=True)
    drain_thread.start()

    try:
        if not wait_for_health(host, port, proc, timeout_s=240.0):
            print("\nERROR: llama-server failed to become ready! Last log lines:", file=sys.stderr)
            for ln in log_lines[-25:]:
                print("  " + ln, file=sys.stderr)
            return 1

        load_s = time.monotonic() - t_start
        print(f"\n[PicoCode Bench] Server ready ({load_s:.1f}s). Sending coding benchmark prompt...")

        payload = {
            "model": plan["model_id"],
            "messages": [
                {"role": "system", "content": "You are a concise, expert Python systems engineer. Output clean, bug-free code."},
                {"role": "user", "content": "Write a thread-safe Python LRU cache class with O(1) get and put using OrderedDict, plus a 3-line unit test. Keep it concise."},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
        req = urllib.request.Request(
            f"http://{host}:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_req = time.monotonic()
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        req_s = time.monotonic() - t_req

        timings = body.get("timings") or {}
        usage = body.get("usage") or {}
        content = ""
        choices = body.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            if reasoning and not content:
                content = f"[reasoning]\n{reasoning}"

        pp_tps = timings.get("prompt_per_second")
        tg_tps = timings.get("predicted_per_second")
        draft_acc = timings.get("draft_n_accepted")
        draft_tot = timings.get("draft_n")

        print("\n================ BENCHMARK RESULT ================")
        print(f"  Model load time   : {load_s:.2f} s")
        print(f"  Request time      : {req_s:.2f} s")
        print(f"  Prompt eval (pp)  : {pp_tps:.2f} tok/s" if isinstance(pp_tps, (int, float)) else f"  Prompt tokens     : {usage.get('prompt_tokens')}")
        print(f"  Generation (tg)   : {tg_tps:.2f} tok/s" if isinstance(tg_tps, (int, float)) else f"  Completion tokens : {usage.get('completion_tokens')}")
        if draft_tot:
            rate = (draft_acc or 0) / max(1, draft_tot) * 100.0
            print(f"  DSpark Acceptance : {draft_acc}/{draft_tot} ({rate:.1f}%)")
        print(f"  Peak Dedicated    : {peak_ded:.0f} MiB ({peak_ded/1024:.2f} GiB)")
        print(f"  Peak Shared       : {peak_shr:.0f} MiB ({peak_shr/1024:.2f} GiB)")
        print("--------------------------------------------------")
        print(content[:700] + ("..." if len(content) > 700 else ""))
        print("==================================================\n")
        return 0
    finally:
        stop_mon.set()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
        mon_thread.join(timeout=2)
        drain_thread.join(timeout=2)


def main() -> int:
    configure_utf8()
    reg = load_registry()
    models = reg["models"]

    parser = argparse.ArgumentParser(description="PicoCode Local Coding LLM Server")
    parser.add_argument("--model", choices=list(models.keys()), default=None, help="Model ID to serve")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ctx-size", type=int, default=None, help="Override context window (tokens)")
    parser.add_argument("--threads", type=int, default=None, help="Override CPU threads for MoE experts")
    parser.add_argument("--fa", choices=["auto", "on", "off"], default="auto", help="Flash attention mode")
    parser.add_argument("--kv-type", choices=["q8_0", "q4_0", "f16"], default="q8_0", help="KV cache quantization type (default: q8_0)")
    parser.add_argument("--ngl", type=int, default=None, help="Override -ngl GPU layers")
    parser.add_argument("--no-draft", action="store_true", help="Disable DSpark speculative decoding")
    parser.add_argument("--no-ngram", action="store_true", help="Disable zero-VRAM lossless ngram-mod speculative decoding")
    parser.add_argument("--no-vision", action="store_true", help="Disable mmproj vision projector")
    parser.add_argument("--reasoning-budget", type=int, default=None, help="Cap <think> tokens (-1=unlimited, 0=off, e.g. 512)")
    parser.add_argument("--fast-start", action="store_true", help="Minimize cold-start ramp-up (--no-warmup + OS mmap)")
    parser.add_argument("--bench", action="store_true", help="Run a live coding benchmark and exit")
    parser.add_argument("--max-tokens", type=int, default=192, help="Max tokens for --bench")
    parser.add_argument("--dry-run", action="store_true", help="Print hardware plan & command without starting")
    args = parser.parse_args()

    hw = probe_hardware.probe_hardware(REPO_ROOT / "models")
    model_id = pick_installed_model(reg, args.model)

    server_exe = find_llama_server(hw.get("backend", "vulkan"))
    if server_exe is None and not args.dry_run:
        print("ERROR: llama-server.exe not found! Run `py scripts\\download_models.py --install-engine auto` first.", file=sys.stderr)
        return 1

    try:
        cmd, plan = build_server_command(
            model_id,
            hw,
            reg,
            server_exe=server_exe,
            host=args.host,
            port=args.port,
            ctx_size=args.ctx_size,
            threads=args.threads,
            flash_attn=args.fa,
            kv_type=args.kv_type,
            use_draft=not args.no_draft,
            use_ngram=not args.no_ngram,
            use_vision=not args.no_vision,
            n_gpu_layers=args.ngl,
            reasoning_budget=args.reasoning_budget,
            fast_start=args.fast_start,
            allow_missing_files=args.dry_run,
        )
    except FileNotFoundError as exc:
        prof_map = {"qwen3-coder-30b": "qwen3-coder", "qwen25-coder-7b": "starter-7b", "inkling2-mini": "inkling2-mini"}
        prof_hint = prof_map.get(model_id, model_id)
        print(f"ERROR: {exc}\nDownload model with: py scripts\\download_models.py --profile {prof_hint}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(json.dumps({"hardware": hw, "plan": plan, "command": cmd}, indent=2, ensure_ascii=False))
        return 0

    if args.bench:
        return run_benchmark(cmd, plan, args.host, args.port, max_tokens=args.max_tokens)

    print("============================================================")
    print(f"  PicoCode OpenAI API Server — {plan['label']}")
    print("============================================================")
    print(f"  GPU / Backend : {plan['gpu_name']} ({plan['backend'].upper()}, {plan['vram_total_gib']:.1f} GiB VRAM)")
    print(f"  MoE Offload   : {plan['moe_cpu_override'] or 'Full GPU (-ngl ' + str(plan['n_gpu_layers']) + ')'}")
    print(f"  Context / KV  : {plan['ctx_size']} tokens | KV={plan['kv_cache']} | FA={plan['flash_attn']} | Threads={plan['threads']}")
    print(f"  DSpark / Vis  : Draft={'ON' if plan['draft_model'] else 'OFF'} | Vision={'ON' if plan['mmproj_model'] else 'OFF'}")
    print(f"  OpenAI API    : {plan['api_base']}")
    if plan["warning"]:
        print(f"  [WARNING]     : {plan['warning']}")
    print("  Press Ctrl+C to stop")
    print("============================================================\n")

    proc = subprocess.Popen(cmd)

    def _sig_handler(_signum: int, _frame: Any) -> None:
        if proc.poll() is None:
            proc.terminate()

    signal.signal(signal.SIGINT, _sig_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _sig_handler)

    try:
        return proc.wait()
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
        return 0


if __name__ == "__main__":
    sys.exit(main())
