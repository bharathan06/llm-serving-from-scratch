import argparse
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerBase

from common.bench import BYTES_PER_MIB, Engine, GpuMonitor, load_json, measure, plot_bars, plot_lines, save_json
from common.model import load, make_prompt
from s00_baseline.engine import Step00Engine
from s00_baseline.part_a import HfNoCacheEngine

RESULTS_FOLDER = Path(__file__).parent / "results"

FULL_SETTINGS = {
    "repeats": 3,
    "e1_prompt_tokens": 10,
    "e1_new_tokens": 300,
    "e2_prompt_tokens": 128,
    "e2_new_tokens": [100, 300],
    "e3_prompt_tokens": 10,
    "e3_new_tokens": 50,
    "e4_sequence_lengths": [10, 64, 128, 300, 512, 1024],
}

QUICK_SETTINGS = {
    "repeats": 1,
    "e1_prompt_tokens": 10,
    "e1_new_tokens": 20,
    "e2_prompt_tokens": 128,
    "e2_new_tokens": [5, 10],
    "e3_prompt_tokens": 10,
    "e3_new_tokens": 5,
    "e4_sequence_lengths": [10, 128],
}

RESULT_SENTENCE_START = 10
RESULT_SENTENCE_END = 300


def sequence_lengths(prompt_len: int, num_steps: int) -> list[int]:
    return [prompt_len + step_index for step_index in range(num_steps)]


def run_e1(
    engine: Engine,
    hf_engine: Engine,
    tokenizer: PreTrainedTokenizerBase,
    device: str,
    settings: dict,
) -> Path:
    prompt_len = settings["e1_prompt_tokens"]
    new_tokens = settings["e1_new_tokens"]
    input_ids = make_prompt(tokenizer, prompt_len, device)
    with GpuMonitor() as monitor:
        mine = measure(engine, input_ids, new_tokens, device, repeats=settings["repeats"])
        hf_no_cache = measure(hf_engine, input_ids, new_tokens, device, repeats=settings["repeats"])
    data = {
        "experiment": "E1 step time vs sequence length",
        "sequence_lengths": sequence_lengths(prompt_len, new_tokens),
        "mine": mine,
        "hf_no_cache": hf_no_cache,
        "gpu_samples": monitor.samples,
    }
    path = save_json(data, RESULTS_FOLDER, "e1_step_time")
    plot_lines(
        path,
        {
            "My engine": ("sequence_lengths", "mine.step_ms"),
            "HF model, my no-cache loop": ("sequence_lengths", "hf_no_cache.step_ms"),
        },
        "Sequence length fed to the model (tokens)",
        "Step time (ms)",
        f"E1: step time vs sequence length, no KV cache ({device})",
        "step_time",
    )
    return path


def run_e2(engine: Engine, tokenizer: PreTrainedTokenizerBase, device: str, settings: dict) -> Path:
    prompt_len = settings["e2_prompt_tokens"]
    input_ids = make_prompt(tokenizer, prompt_len, device)
    runs = {}
    with GpuMonitor() as monitor:
        for new_tokens in settings["e2_new_tokens"]:
            runs[str(new_tokens)] = measure(engine, input_ids, new_tokens, device, repeats=settings["repeats"])
    data = {
        "experiment": "E2 total generation time",
        "prompt_len": prompt_len,
        "runs": runs,
        "gpu_samples": monitor.samples,
    }
    path = save_json(data, RESULTS_FOLDER, "e2_total_time")
    bars = {f"{new_tokens} new tokens": f"runs.{new_tokens}.metrics.e2e_ms.p50" for new_tokens in runs}
    plot_bars(
        path,
        bars,
        "Total generation time (ms)",
        f"E2: total time from a {prompt_len}-token prompt ({device})",
        "total_time",
    )
    return path


def run_e3(gpu_engine: Engine, tokenizer: PreTrainedTokenizerBase, settings: dict) -> Path:
    prompt_len = settings["e3_prompt_tokens"]
    new_tokens = settings["e3_new_tokens"]

    gpu_input_ids = make_prompt(tokenizer, prompt_len, "cuda")
    with GpuMonitor() as monitor:
        gpu = measure(gpu_engine, gpu_input_ids, new_tokens, "cuda", repeats=settings["repeats"])

    _, cpu_weights, _, cpu_config = load(device="cpu")
    cpu_engine = Step00Engine(cpu_weights, cpu_config)
    cpu_input_ids = make_prompt(tokenizer, prompt_len, "cpu")
    cpu = measure(cpu_engine, cpu_input_ids, new_tokens, "cpu", repeats=settings["repeats"])

    data = {
        "experiment": "E3 GPU vs CPU",
        "sequence_lengths": sequence_lengths(prompt_len, new_tokens),
        "gpu": gpu,
        "cpu": cpu,
        "same_tokens": gpu["output_ids"] == cpu["output_ids"],
        "gpu_samples": monitor.samples,
    }
    path = save_json(data, RESULTS_FOLDER, "e3_gpu_vs_cpu")
    plot_bars(
        path,
        {"GPU": "gpu.metrics.e2e_ms.p50", "CPU": "cpu.metrics.e2e_ms.p50"},
        "Total generation time (ms)",
        f"E3: {new_tokens} new tokens, GPU vs CPU",
        "total_time",
    )
    plot_lines(
        path,
        {"GPU": ("sequence_lengths", "gpu.step_ms"), "CPU": ("sequence_lengths", "cpu.step_ms")},
        "Sequence length fed to the model (tokens)",
        "Step time (ms)",
        "E3: step time, GPU vs CPU",
        "step_time",
    )
    return path


def run_e4(engine: Engine, tokenizer: PreTrainedTokenizerBase, settings: dict) -> Path:
    lengths = settings["e4_sequence_lengths"]
    resident_mib = torch.cuda.memory_allocated() / BYTES_PER_MIB
    peak_memory_mib = []
    with GpuMonitor() as monitor:
        for seq_len in lengths:
            input_ids = make_prompt(tokenizer, seq_len, "cuda")
            result = measure(engine, input_ids, 1, "cuda", warmup=1, repeats=1)
            peak_memory_mib.append(result["peak_memory_mib"])
    data = {
        "experiment": "E4 peak GPU memory vs sequence length",
        "sequence_lengths": lengths,
        "peak_memory_mib": peak_memory_mib,
        "resident_memory_mib": [resident_mib for _ in lengths],
        "gpu_samples": monitor.samples,
    }
    path = save_json(data, RESULTS_FOLDER, "e4_peak_memory")
    plot_lines(
        path,
        {
            "Peak allocated during one forward pass": ("sequence_lengths", "peak_memory_mib"),
            "Allocated before the run (weights)": ("sequence_lengths", "resident_memory_mib"),
        },
        "Sequence length (tokens)",
        "GPU memory (MiB)",
        "E4: peak GPU memory vs sequence length",
        "peak_memory",
    )
    return path


def step_ms_at(data: dict, run_key: str, seq_len: int) -> tuple[int, float]:
    lengths = data["sequence_lengths"]
    target = min(max(seq_len, lengths[0]), lengths[-1])
    index = lengths.index(target)
    return target, data[run_key]["step_ms"][index]


def print_summary(e1_path: Path, e2_path: Path, e3_path: Path | None, e4_path: Path | None) -> None:
    e1_payload = load_json(e1_path)
    e1 = e1_payload["data"]
    e2 = load_json(e2_path)["data"]

    rows = []
    for run_key, label in [("mine", "my engine"), ("hf_no_cache", "HF no-cache loop")]:
        start_len, start_ms = step_ms_at(e1, run_key, RESULT_SENTENCE_START)
        end_len, end_ms = step_ms_at(e1, run_key, RESULT_SENTENCE_END)
        rows.append(("E1", f"{label}, step at {start_len} tokens", f"{start_ms:.1f} ms"))
        rows.append(("E1", f"{label}, step at {end_len} tokens", f"{end_ms:.1f} ms"))
    for new_tokens, run in e2["runs"].items():
        total_ms = run["metrics"]["e2e_ms"]["p50"]
        rows.append(("E2", f"{new_tokens} new tokens from {e2['prompt_len']}", f"{total_ms:.1f} ms"))
    if e3_path is not None:
        e3 = load_json(e3_path)["data"]
        for run_key in ["gpu", "cpu"]:
            total_ms = e3[run_key]["metrics"]["e2e_ms"]["p50"]
            rows.append(("E3", f"{run_key.upper()} total", f"{total_ms:.1f} ms"))
        rows.append(("E3", "GPU and CPU tokens identical", str(e3["same_tokens"])))
    if e4_path is not None:
        e4 = load_json(e4_path)["data"]
        for seq_len, peak_mib in zip(e4["sequence_lengths"], e4["peak_memory_mib"]):
            rows.append(("E4", f"peak memory at {seq_len} tokens", f"{peak_mib:.0f} MiB"))

    print(f"\n{'exp':<4} {'measurement':<45} {'value':>12}")
    for experiment, measurement, value in rows:
        print(f"{experiment:<4} {measurement:<45} {value:>12}")

    start_len, start_ms = step_ms_at(e1, "mine", RESULT_SENTENCE_START)
    end_len, end_ms = step_ms_at(e1, "mine", RESULT_SENTENCE_END)
    device_name = e1_payload["env"]["gpu_name"] or "CPU"
    print(
        f"\nWithout a KV cache, each decode step went from {start_ms:.1f} ms at {start_len} tokens "
        f"to {end_ms:.1f} ms at {end_len} tokens on a {device_name} (FP32)."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    settings = QUICK_SETTINGS if args.quick else FULL_SETTINGS

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hf_model, weights, tokenizer, config = load(device=device)      #loads model weights onto gpu memory (1.9GB for FP32)
    engine = Step00Engine(weights, config)
    hf_engine = HfNoCacheEngine(hf_model)

    e1_path = run_e1(engine, hf_engine, tokenizer, device, settings)
    print(f"E1 saved {e1_path}")
    e2_path = run_e2(engine, tokenizer, device, settings)
    print(f"E2 saved {e2_path}")

    e3_path = None
    e4_path = None
    if device == "cuda":
        e4_path = run_e4(engine, tokenizer, settings)
        print(f"E4 saved {e4_path}")
        e3_path = run_e3(engine, tokenizer, settings)
        print(f"E3 saved {e3_path}")
    else:
        print("No GPU found: skipping E3 and E4")

    print_summary(e1_path, e2_path, e3_path, e4_path)

#start here : 
if __name__ == "__main__":
    main()
