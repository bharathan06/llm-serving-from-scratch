import argparse
import time
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerBase

from common.bench import (
    BYTES_PER_GB,
    BYTES_PER_MIB,
    FLOPS_PER_TFLOP,
    SECONDS_TO_MS,
    Engine,
    GpuMonitor,
    decode_step_bytes,
    decode_step_flops,
    load_json,
    measure,
    measure_copy_bandwidth,
    measure_matmul_tflops,
    plot_bars,
    plot_lines,
    save_json,
    weight_bytes_per_decode_step,
)
from common.model import Config, load, make_prompt
from s00_baseline.engine import Step00Engine
from s01_kv_cache.engine import KVCache, Step01Engine
from s01_kv_cache.hf_reference import HfCacheEngine

RESULTS_FOLDER = Path(__file__).parent / "results"
QUICK_RESULTS_FOLDER = RESULTS_FOLDER / "quick"

S00_KEY = "s00_no_cache"
S01_KEY = "s01_kv_cache"
HF_KEY = "hf_cache"

SHORT_NAMES = {S00_KEY: "s00", S01_KEY: "s01", HF_KEY: "hf"}
SERIES_LABELS = {
    S00_KEY: "Step 00, no cache",
    S01_KEY: "Step 01, my KV cache",
    HF_KEY: "HF model, HF KV cache",
}

FULL_SETTINGS = {
    "repeats": 3,
    "e1_prompt_tokens": 10,
    "e1_new_tokens": 300,
    "e2_prompt_tokens": 128,
    "e2_new_tokens": {S00_KEY: [100], S01_KEY: [100, 300], HF_KEY: [100, 300]},
    "e4_sequence_lengths": [10, 64, 128, 300, 512, 1024],
    "e4_decode_prompt_tokens": 10,
}

QUICK_SETTINGS = {
    "repeats": 1,
    "e1_prompt_tokens": 10,
    "e1_new_tokens": 20,
    "e2_prompt_tokens": 128,
    "e2_new_tokens": {S00_KEY: [5, 10], S01_KEY: [5, 10], HF_KEY: [5, 10]},
    "e4_sequence_lengths": [10, 128],
    "e4_decode_prompt_tokens": 10,
}

RESULT_SENTENCE_START = 10
RESULT_SENTENCE_END = 300
T2000_SPEC_GB_S = 128.0
TOKEN_ID_TRANSFER_BYTES = 8
PREFILL_STEPS = 1


def sequence_lengths(prompt_len: int, num_steps: int) -> list[int]:
    return [prompt_len + step_index for step_index in range(num_steps)]


def kv_bytes_per_token(config: Config, dtype: torch.dtype) -> int:
    return KVCache(config, 1, "cpu", dtype).bytes_per_token()


def timed_measure(
    label: str,
    engine: Engine,
    input_ids: torch.Tensor,
    new_tokens: int,
    device: str,
    warmup: int = 1,
    repeats: int = 3,
) -> dict:
    print(f"{label}: started", flush=True)
    start_time = time.perf_counter()
    result = measure(engine, input_ids, new_tokens, device, warmup=warmup, repeats=repeats)
    elapsed_s = time.perf_counter() - start_time
    print(f"{label}: done in {elapsed_s:.1f} s", flush=True)
    return result


def append_row(columns: dict[str, list], row: dict) -> None:
    for key, value in row.items():
        columns.setdefault(key, []).append(value)


def run_e1(
    engines: dict[str, Engine],
    tokenizer: PreTrainedTokenizerBase,
    device: str,
    settings: dict,
    results_folder: Path,
) -> Path:
    prompt_len = settings["e1_prompt_tokens"]
    new_tokens = settings["e1_new_tokens"]
    input_ids = make_prompt(tokenizer, prompt_len, device)
    runs = {}
    with GpuMonitor() as monitor:
        for engine_key, engine in engines.items():
            label = f"E1 {SHORT_NAMES[engine_key]} {new_tokens} tokens"
            runs[engine_key] = timed_measure(label, engine, input_ids, new_tokens, device, repeats=settings["repeats"])
    reference_ids = runs[S00_KEY]["output_ids"]
    data = {
        "experiment": "E1 step time vs sequence length",
        "note": (
            "step 0 of s01_kv_cache and hf_cache is the prefill of the whole prompt; "
            "every later step feeds one token and reads the cache"
        ),
        "prompt_len": prompt_len,
        "sequence_lengths": sequence_lengths(prompt_len, new_tokens),
        **runs,
        "same_tokens_as_s00": {engine_key: run["output_ids"] == reference_ids for engine_key, run in runs.items()},
        "gpu_samples": monitor.samples,
    }
    path = save_json(data, results_folder, "e1_step_time")
    plot_lines(
        path,
        {SERIES_LABELS[engine_key]: ("sequence_lengths", f"{engine_key}.step_ms") for engine_key in runs},
        "Sequence length fed to the model (tokens)",
        "Step time (ms)",
        f"E1: step time vs sequence length ({device})",
        "step_time",
    )
    plot_lines(
        path,
        {SERIES_LABELS[engine_key]: ("sequence_lengths", f"{engine_key}.step_ms") for engine_key in [S01_KEY, HF_KEY]},
        "Sequence length fed to the model (tokens)",
        "Step time (ms)",
        f"E1: step time with a KV cache, step 0 is prefill ({device})",
        "step_time_cache_only",
    )
    return path


def run_e2(
    engines: dict[str, Engine],
    tokenizer: PreTrainedTokenizerBase,
    device: str,
    settings: dict,
    results_folder: Path,
) -> Path:
    prompt_len = settings["e2_prompt_tokens"]
    input_ids = make_prompt(tokenizer, prompt_len, device)
    runs = {engine_key: {} for engine_key in engines}
    summary = {engine_key: {} for engine_key in engines}
    with GpuMonitor() as monitor:
        for engine_key, engine in engines.items():
            for new_tokens in settings["e2_new_tokens"][engine_key]:
                label = f"E2 {SHORT_NAMES[engine_key]} {new_tokens} tokens"
                result = timed_measure(label, engine, input_ids, new_tokens, device, repeats=settings["repeats"])
                runs[engine_key][str(new_tokens)] = result
                summary[engine_key][str(new_tokens)] = {
                    "e2e_ms_p50": result["metrics"]["e2e_ms"]["p50"],
                    "ttft_ms_p50": result["metrics"]["ttft_ms"]["p50"],
                    "tpot_ms_p50": result["metrics"]["tpot_ms"]["p50"],
                }
    data = {
        "experiment": "E2 total generation time",
        "note": "in full runs s00_no_cache skips 300 new tokens: that run is a parked anomaly",
        "new_tokens_per_engine": settings["e2_new_tokens"],
        "prompt_len": prompt_len,
        "runs": runs,
        "summary": summary,
        "gpu_samples": monitor.samples,
    }
    path = save_json(data, results_folder, "e2_total_time")
    bars = {
        f"{SHORT_NAMES[engine_key]} {new_tokens}": f"runs.{engine_key}.{new_tokens}.metrics.e2e_ms.p50"
        for engine_key, engine_runs in runs.items()
        for new_tokens in engine_runs
    }
    plot_bars(
        path,
        bars,
        "Total generation time (ms)",
        f"E2: total time from a {prompt_len}-token prompt ({device})",
        "total_time",
    )
    return path


def run_e4(
    s00_engine: Step00Engine,
    s01_engine: Step01Engine,
    tokenizer: PreTrainedTokenizerBase,
    config: Config,
    dtype: torch.dtype,
    settings: dict,
    results_folder: Path,
) -> Path:
    lengths = settings["e4_sequence_lengths"]
    decode_prompt_len = settings["e4_decode_prompt_tokens"]
    s01_engine.last_cache = None
    resident_mib = torch.cuda.memory_allocated() / BYTES_PER_MIB
    bytes_per_token = kv_bytes_per_token(config, dtype)

    s00_forward_peak_mib = []
    s01_decode_peak_mib = []
    s01_new_tokens = []
    with GpuMonitor() as monitor:
        for seq_len in lengths:
            input_ids = make_prompt(tokenizer, seq_len, "cuda")
            label = f"E4 s00 forward over {seq_len} tokens"
            result = timed_measure(label, s00_engine, input_ids, 1, "cuda", warmup=1, repeats=1)
            s00_forward_peak_mib.append(result["peak_memory_mib"])

        decode_input_ids = make_prompt(tokenizer, decode_prompt_len, "cuda")
        for seq_len in lengths:
            new_tokens = max(seq_len - decode_prompt_len, 1)
            label = f"E4 s01 decode up to {seq_len} tokens"
            result = timed_measure(label, s01_engine, decode_input_ids, new_tokens, "cuda", warmup=1, repeats=1)
            s01_decode_peak_mib.append(result["peak_memory_mib"])
            s01_new_tokens.append(new_tokens)
    s01_engine.last_cache = None

    data = {
        "experiment": "E4 peak GPU memory vs sequence length",
        "sequence_lengths": lengths,
        "s00_forward_peak_mib": s00_forward_peak_mib,
        "s01_decode_peak_mib": s01_decode_peak_mib,
        "s01_decode_prompt_len": decode_prompt_len,
        "s01_new_tokens": s01_new_tokens,
        "kv_bytes_per_token": bytes_per_token,
        "kv_cache_mib": [bytes_per_token * seq_len / BYTES_PER_MIB for seq_len in lengths],
        "resident_memory_mib": [resident_mib for _ in lengths],
        "gpu_samples": monitor.samples,
    }
    path = save_json(data, results_folder, "e4_peak_memory")
    plot_lines(
        path,
        {
            "Step 00: peak during one forward pass": ("sequence_lengths", "s00_forward_peak_mib"),
            "Step 01: peak while decoding up to this length": ("sequence_lengths", "s01_decode_peak_mib"),
            "KV cache size": ("sequence_lengths", "kv_cache_mib"),
            "Allocated before the runs (weights)": ("sequence_lengths", "resident_memory_mib"),
        },
        "Sequence length (tokens)",
        "GPU memory (MiB)",
        "E4: peak GPU memory vs sequence length",
        "peak_memory",
    )
    return path


def run_e5(
    e1_path: Path,
    weights: dict[str, torch.Tensor],
    config: Config,
    device: str,
    results_folder: Path,
) -> Path:
    e1 = load_json(e1_path)["data"]
    prompt_len = e1["prompt_len"]
    dtype = weights["model.embed_tokens.weight"].dtype
    bytes_per_token = kv_bytes_per_token(config, dtype)
    weight_bytes = weight_bytes_per_decode_step(weights, config)

    torch.cuda.empty_cache()
    with GpuMonitor() as monitor:
        print("E5 copy bandwidth and matmul throughput: started", flush=True)
        start_time = time.perf_counter()
        bandwidth = measure_copy_bandwidth(device)
        matmul = measure_matmul_tflops(device)
        elapsed_s = time.perf_counter() - start_time
        print(f"E5 copy bandwidth and matmul throughput: done in {elapsed_s:.1f} s", flush=True)

    measured_peak_gb_s = bandwidth["median_gb_s"]
    measured_tflops = matmul["median_tflops"]
    machine_balance = measured_tflops * FLOPS_PER_TFLOP / (measured_peak_gb_s * BYTES_PER_GB)

    s01_decode = {}
    s01_step_ms = e1[S01_KEY]["step_ms"]
    for step_index in range(PREFILL_STEPS, len(s01_step_ms)):
        context_len = prompt_len + step_index
        step_bytes = decode_step_bytes(weight_bytes["total"], bytes_per_token, context_len)
        step_flops = decode_step_flops(config, 1, context_len, 1)
        step_ms = s01_step_ms[step_index]
        achieved_gb_s = step_bytes["total"] / (step_ms / SECONDS_TO_MS) / BYTES_PER_GB
        append_row(
            s01_decode,
            {
                "context_lengths": context_len,
                "weight_bytes": step_bytes["weights"],
                "kv_read_bytes": step_bytes["kv_read"],
                "kv_write_bytes": step_bytes["kv_write"],
                "bytes_total": step_bytes["total"],
                "flops_linear": step_flops["linear"],
                "flops_attention": step_flops["attention"],
                "flops_lm_head": step_flops["lm_head"],
                "flops": step_flops["total"],
                "arithmetic_intensity": step_flops["total"] / step_bytes["total"],
                "step_ms": step_ms,
                "achieved_gb_s": achieved_gb_s,
                "efficiency_vs_measured_peak": achieved_gb_s / measured_peak_gb_s,
                "efficiency_vs_spec": achieved_gb_s / T2000_SPEC_GB_S,
                "floor_ms": step_bytes["total"] / (measured_peak_gb_s * BYTES_PER_GB) * SECONDS_TO_MS,
                "measured_peak_gb_s": measured_peak_gb_s,
                "spec_gb_s": T2000_SPEC_GB_S,
            },
        )

    s00_no_cache = {}
    for step_index, step_ms in enumerate(e1[S00_KEY]["step_ms"]):
        seq_len = prompt_len + step_index
        step_flops = decode_step_flops(config, seq_len, seq_len, 1)
        append_row(
            s00_no_cache,
            {
                "sequence_lengths": seq_len,
                "weight_bytes": weight_bytes["total"],
                "flops_linear": step_flops["linear"],
                "flops_attention": step_flops["attention"],
                "flops_lm_head": step_flops["lm_head"],
                "flops": step_flops["total"],
                "arithmetic_intensity": step_flops["total"] / weight_bytes["total"],
                "step_ms": step_ms,
            },
        )

    unique_tensor_bytes = {tensor.data_ptr(): tensor.nbytes for tensor in weights.values()}
    data = {
        "experiment": "E5 where the memory moves per token",
        "e1_source": str(e1_path),
        "prompt_len": prompt_len,
        "copy_bandwidth": bandwidth,
        "matmul": matmul,
        "measured_peak_gb_s": measured_peak_gb_s,
        "measured_peak_source": "median of measure_copy_bandwidth, counting one read and one write per byte copied",
        "spec_gb_s": T2000_SPEC_GB_S,
        "measured_tflops": measured_tflops,
        "machine_balance_flops_per_byte": machine_balance,
        "kv_bytes_per_token": bytes_per_token,
        "weight_bytes_per_decode_step": weight_bytes,
        "s01_decode": s01_decode,
        "s00_no_cache": s00_no_cache,
        "load_path": {
            "route": "SSD -> RAM -> PCIe -> VRAM, once at load",
            "weight_bytes_moved_once": sum(unique_tensor_bytes.values()),
            "weight_bytes_sum_of_state_dict_tensors": sum(tensor.nbytes for tensor in weights.values()),
            "note": "the LM head is tied to the embedding, so the unique total counts that tensor once",
            "per_token_gpu_to_cpu_bytes": TOKEN_ID_TRANSFER_BYTES,
            "per_token_transfer": ".item() on the int64 token id after argmax",
        },
        "gpu_samples": monitor.samples,
    }
    path = save_json(data, results_folder, "e5_memory_movement")
    plot_lines(
        path,
        {
            "Step 01 decode, achieved": ("s01_decode.context_lengths", "s01_decode.achieved_gb_s"),
            "Measured copy bandwidth": ("s01_decode.context_lengths", "s01_decode.measured_peak_gb_s"),
            "T2000 spec": ("s01_decode.context_lengths", "s01_decode.spec_gb_s"),
        },
        "Context length (tokens)",
        "Bandwidth (GB/s)",
        "E5: achieved memory bandwidth per decode step",
        "achieved_bandwidth",
    )
    plot_lines(
        path,
        {
            "Step 01 decode, measured": ("s01_decode.context_lengths", "s01_decode.step_ms"),
            "Bandwidth floor (bytes / measured peak)": ("s01_decode.context_lengths", "s01_decode.floor_ms"),
        },
        "Context length (tokens)",
        "Step time (ms)",
        "E5: decode step time vs bandwidth floor",
        "step_time_vs_floor",
    )
    plot_lines(
        path,
        {
            SERIES_LABELS[S00_KEY]: ("s00_no_cache.sequence_lengths", "s00_no_cache.flops"),
            SERIES_LABELS[S01_KEY]: ("s01_decode.context_lengths", "s01_decode.flops"),
        },
        "Sequence length (tokens)",
        "FLOPs per step",
        "E5: FLOPs per generated token",
        "flops_per_step",
        log_y=True,
    )
    return path


def clamped_index(lengths: list[int], seq_len: int) -> int:
    target = min(max(seq_len, lengths[0]), lengths[-1])
    return lengths.index(target)


def step_ms_at(data: dict, run_key: str, seq_len: int, first_step: int = 0) -> tuple[int, float]:
    lengths = data["sequence_lengths"][first_step:]
    index = clamped_index(lengths, seq_len)
    return lengths[index], data[run_key]["step_ms"][first_step + index]


def print_summary(e1_path: Path, e2_path: Path, e4_path: Path | None, e5_path: Path | None) -> None:
    e1_payload = load_json(e1_path)
    e1 = e1_payload["data"]
    e2 = load_json(e2_path)["data"]
    device_name = e1_payload["env"]["gpu_name"] or "CPU"

    decode_start_len, _ = step_ms_at(e1, S01_KEY, RESULT_SENTENCE_START, PREFILL_STEPS)
    decode_end_len, _ = step_ms_at(e1, S01_KEY, RESULT_SENTENCE_END, PREFILL_STEPS)

    rows = []
    for run_key in [S00_KEY, S01_KEY, HF_KEY]:
        for seq_len in [decode_start_len, decode_end_len]:
            _, step_ms = step_ms_at(e1, run_key, seq_len)
            rows.append(("E1", f"{SHORT_NAMES[run_key]} step at {seq_len} tokens", f"{step_ms:.1f} ms"))
        rows.append(("E1", f"{SHORT_NAMES[run_key]} same tokens as s00", str(e1["same_tokens_as_s00"][run_key])))
    for run_key, engine_summary in e2["summary"].items():
        for new_tokens, values in engine_summary.items():
            name = f"{SHORT_NAMES[run_key]} {new_tokens} new tokens"
            rows.append(("E2", f"{name}, total", f"{values['e2e_ms_p50']:.1f} ms"))
            rows.append(("E2", f"{name}, TTFT", f"{values['ttft_ms_p50']:.1f} ms"))
            rows.append(("E2", f"{name}, TPOT", f"{values['tpot_ms_p50']:.1f} ms"))

    e4 = None
    if e4_path is not None:
        e4 = load_json(e4_path)["data"]
        for index, seq_len in enumerate(e4["sequence_lengths"]):
            rows.append(("E4", f"s00 forward peak at {seq_len} tokens", f"{e4['s00_forward_peak_mib'][index]:.0f} MiB"))
            rows.append(("E4", f"s01 decode peak at {seq_len} tokens", f"{e4['s01_decode_peak_mib'][index]:.0f} MiB"))
            rows.append(("E4", f"KV cache at {seq_len} tokens", f"{e4['kv_cache_mib'][index]:.1f} MiB"))

    e5 = None
    e5_index = 0
    if e5_path is not None:
        e5 = load_json(e5_path)["data"]
        decode = e5["s01_decode"]
        e5_index = clamped_index(decode["context_lengths"], RESULT_SENTENCE_END)
        context_len = decode["context_lengths"][e5_index]
        rows.append(("E5", "measured copy bandwidth", f"{e5['measured_peak_gb_s']:.1f} GB/s"))
        rows.append(("E5", "measured FP32 matmul", f"{e5['measured_tflops']:.2f} TFLOPS"))
        rows.append(("E5", "machine balance", f"{e5['machine_balance_flops_per_byte']:.1f} FLOP/B"))
        rows.append(("E5", f"bytes per decode step at {context_len}", f"{decode['bytes_total'][e5_index] / BYTES_PER_GB:.3f} GB"))
        rows.append(("E5", f"arithmetic intensity at {context_len}", f"{decode['arithmetic_intensity'][e5_index]:.2f} FLOP/B"))
        rows.append(("E5", f"achieved bandwidth at {context_len}", f"{decode['achieved_gb_s'][e5_index]:.1f} GB/s"))
        rows.append(("E5", f"bandwidth floor at {context_len}", f"{decode['floor_ms'][e5_index]:.1f} ms"))

    print(f"\n{'exp':<4} {'measurement':<45} {'value':>14}")
    for experiment, measurement, value in rows:
        print(f"{experiment:<4} {measurement:<45} {value:>14}")

    _, s01_start_ms = step_ms_at(e1, S01_KEY, decode_start_len, PREFILL_STEPS)
    _, s01_end_ms = step_ms_at(e1, S01_KEY, decode_end_len, PREFILL_STEPS)
    _, s00_start_ms = step_ms_at(e1, S00_KEY, decode_start_len)
    _, s00_end_ms = step_ms_at(e1, S00_KEY, decode_end_len)
    print(
        f"\nWith a KV cache, each decode step went from {s01_start_ms:.1f} ms at {decode_start_len} tokens "
        f"to {s01_end_ms:.1f} ms at {decode_end_len} tokens on a {device_name} (FP32), "
        f"vs {s00_start_ms:.1f} ms → {s00_end_ms:.1f} ms without a cache."
    )

    shared_lengths = [new_tokens for new_tokens in e2["summary"][S00_KEY] if new_tokens in e2["summary"][S01_KEY]]
    if shared_lengths:
        new_tokens = shared_lengths[0]
        s00_total_ms = e2["summary"][S00_KEY][new_tokens]["e2e_ms_p50"]
        s01_total_ms = e2["summary"][S01_KEY][new_tokens]["e2e_ms_p50"]
        print(
            f"Generating {new_tokens} tokens from a {e2['prompt_len']}-token prompt took {s00_total_ms:.0f} ms "
            f"without a cache and {s01_total_ms:.0f} ms with one ({s00_total_ms / s01_total_ms:.1f}× faster)."
        )

    if e5 is not None:
        decode = e5["s01_decode"]
        print(
            f"Each decode step moves about {decode['bytes_total'][e5_index] / BYTES_PER_GB:.2f} GB; "
            f"achieved {decode['achieved_gb_s'][e5_index]:.1f} GB/s = "
            f"{decode['efficiency_vs_measured_peak'][e5_index] * 100:.0f}% of the measured "
            f"{e5['measured_peak_gb_s']:.1f} GB/s peak; the bandwidth floor is "
            f"{decode['floor_ms'][e5_index]:.1f} ms vs {decode['step_ms'][e5_index]:.1f} ms measured."
        )

    if e4 is not None:
        last_len = e4["sequence_lengths"][-1]
        print(
            f"At {last_len} tokens, peak GPU memory was {e4['s00_forward_peak_mib'][-1]:.0f} MiB for one "
            f"Step 00 forward pass and {e4['s01_decode_peak_mib'][-1]:.0f} MiB for Step 01 decoding; "
            f"the KV cache itself is {e4['kv_cache_mib'][-1]:.1f} MiB."
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    settings = QUICK_SETTINGS if args.quick else FULL_SETTINGS
    results_folder = QUICK_RESULTS_FOLDER if args.quick else RESULTS_FOLDER

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hf_model, weights, tokenizer, config = load(device=device)
    dtype = weights["model.embed_tokens.weight"].dtype
    s00_engine = Step00Engine(weights, config)
    s01_engine = Step01Engine(weights, config)
    engines = {S00_KEY: s00_engine, S01_KEY: s01_engine, HF_KEY: HfCacheEngine(hf_model)}

    e1_path = run_e1(engines, tokenizer, device, settings, results_folder)
    print(f"E1 saved {e1_path}")
    e2_path = run_e2(engines, tokenizer, device, settings, results_folder)
    print(f"E2 saved {e2_path}")

    e4_path = None
    e5_path = None
    if device == "cuda":
        e4_path = run_e4(s00_engine, s01_engine, tokenizer, config, dtype, settings, results_folder)
        print(f"E4 saved {e4_path}")
        e5_path = run_e5(e1_path, weights, config, device, results_folder)
        print(f"E5 saved {e5_path}")
    else:
        print("No GPU found: skipping E4 and E5")

    print_summary(e1_path, e2_path, e4_path, e5_path)


if __name__ == "__main__":
    main()
