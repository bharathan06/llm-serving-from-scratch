import json
import math
import platform
import shutil
import statistics
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

if TYPE_CHECKING:
    from common.model import Config

PERCENTILES = (50, 90, 95, 99)
BYTES_PER_MIB = 1024 * 1024
SECONDS_TO_MS = 1000.0
MONITOR_INTERVAL_SECONDS = 0.5
NVIDIA_SMI_TIMEOUT_SECONDS = 5
NVIDIA_SMI_QUERY = [
    "nvidia-smi",
    "--query-gpu=pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw",
    "--format=csv,noheader,nounits",
]
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
GRID_COLOR = "#e4e3dd"
BYTES_PER_GB = 1e9
FLOPS_PER_TFLOP = 1e12
FLOAT32_BYTES = 4
KERNEL_WARMUP_RUNS = 3
LAYER_WEIGHT_PREFIX = "model.layers."


class Engine(Protocol):
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        on_token: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor: ...


@dataclass
class RequestRecord:
    request_id: int
    prompt_len: int
    output_len: int = 0
    arrival_time: float = 0.0
    first_token_time: float = 0.0
    token_times: list[float] = field(default_factory=list)
    finish_time: float = 0.0


def percentile(values: list[float], percent: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    fraction = position - lower_index
    lower_value = ordered[lower_index]
    upper_value = ordered[upper_index]
    return lower_value + (upper_value - lower_value) * fraction


def summarize(values: list[float]) -> dict[str, float]:
    return {f"p{percent}": percentile(values, percent) for percent in PERCENTILES}


def compute_metrics(records: list[RequestRecord], wall_time: float) -> dict:
    ttft_ms = []
    tpot_ms = []
    itl_ms = []
    e2e_ms = []
    for record in records:
        ttft = record.first_token_time - record.arrival_time
        e2e = record.finish_time - record.arrival_time
        ttft_ms.append(ttft * SECONDS_TO_MS)
        e2e_ms.append(e2e * SECONDS_TO_MS)
        if record.output_len > 1:
            tpot = (e2e - ttft) / (record.output_len - 1)
            tpot_ms.append(tpot * SECONDS_TO_MS)
        for previous_time, current_time in zip(record.token_times, record.token_times[1:]):
            itl_ms.append((current_time - previous_time) * SECONDS_TO_MS)

    completed_requests = len(records)
    output_tokens = sum(record.output_len for record in records)
    return {
        "ttft_ms": summarize(ttft_ms),
        "tpot_ms": summarize(tpot_ms),
        "itl_ms": summarize(itl_ms),
        "e2e_ms": summarize(e2e_ms),
        "request_throughput_per_s": completed_requests / wall_time,
        "output_token_throughput_per_s": output_tokens / wall_time,
        "wall_time_s": wall_time,
    }


def step_times_ms(record: RequestRecord) -> list[float]:
    step_ends = record.token_times
    step_starts = [record.arrival_time] + record.token_times[:-1]
    return [(end - start) * SECONDS_TO_MS for start, end in zip(step_starts, step_ends)]


def is_gpu(device: str | torch.device) -> bool:
    return str(device).startswith("cuda")


def synchronize(device: str | torch.device) -> None:
    if is_gpu(device):
        torch.cuda.synchronize(device)


def token_recorder(record: RequestRecord, device: str | torch.device) -> Callable[[int, int], None]:
    def on_token(step_index: int, token_id: int) -> None:
        synchronize(device)
        now = time.perf_counter()
        if step_index == 0:
            record.first_token_time = now
        record.token_times.append(now)

    return on_token


def median_of(entries: list[dict]) -> dict:
    merged = {}
    for key, first_value in entries[0].items():
        column = [entry[key] for entry in entries]
        if isinstance(first_value, dict):
            merged[key] = median_of(column)
        else:
            merged[key] = statistics.median(column)
    return merged


def elementwise_median(rows: list[list[float]]) -> list[float]:
    return [statistics.median(column) for column in zip(*rows)]


def measure(
    engine: Engine,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    device: str | torch.device,
    warmup: int = 1,
    repeats: int = 3,
) -> dict:
    for _ in range(warmup):
        engine.generate(input_ids, max_new_tokens)

    records = []
    metrics_per_repeat = []
    step_ms_per_repeat = []
    peak_memory_mib_per_repeat = []
    output_ids = None
    for repeat in range(repeats):
        if is_gpu(device):
            torch.cuda.reset_peak_memory_stats(device)

        record = RequestRecord(request_id=repeat, prompt_len=input_ids.shape[0])
        on_token = token_recorder(record, device)

        synchronize(device)
        record.arrival_time = time.perf_counter()
        output_ids = engine.generate(input_ids, max_new_tokens, on_token=on_token)
        synchronize(device)
        record.finish_time = time.perf_counter()
        record.output_len = len(record.token_times)

        wall_time = record.finish_time - record.arrival_time
        records.append(record)
        metrics_per_repeat.append(compute_metrics([record], wall_time))
        step_ms_per_repeat.append(step_times_ms(record))
        if is_gpu(device):
            peak_bytes = torch.cuda.max_memory_allocated(device)
            peak_memory_mib_per_repeat.append(peak_bytes / BYTES_PER_MIB)

    peak_memory_mib = None
    if peak_memory_mib_per_repeat:
        peak_memory_mib = statistics.median(peak_memory_mib_per_repeat)

    return {
        "prompt_len": input_ids.shape[0],
        "max_new_tokens": max_new_tokens,
        "device": str(device),
        "warmup": warmup,
        "repeats": repeats,
        "metrics": median_of(metrics_per_repeat),
        "step_ms": elementwise_median(step_ms_per_repeat),
        "peak_memory_mib": peak_memory_mib,
        "metrics_per_repeat": metrics_per_repeat,
        "step_ms_per_repeat": step_ms_per_repeat,
        "peak_memory_mib_per_repeat": peak_memory_mib_per_repeat,
        "records": [asdict(record) for record in records],
        "output_ids": output_ids.tolist(),
    }


def parse_number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


class GpuMonitor:
    def __init__(self, interval_seconds: float = MONITOR_INTERVAL_SECONDS) -> None:
        self.interval_seconds = interval_seconds
        self.samples = []
        self.available = shutil.which("nvidia-smi") is not None
        self.stop_event = threading.Event()
        self.thread = None
        self.start_time = 0.0

    def __enter__(self) -> "GpuMonitor":
        self.start_time = time.perf_counter()
        if self.available:
            self.thread = threading.Thread(target=self.sample_loop, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exception_info: object) -> bool:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        return False

    def sample_loop(self) -> None:
        while not self.stop_event.is_set():
            sample = self.read_sample()
            if sample is not None:
                self.samples.append(sample)
            self.stop_event.wait(self.interval_seconds)

    def read_sample(self) -> dict | None:
        try:
            completed = subprocess.run(
                NVIDIA_SMI_QUERY,
                capture_output=True,
                text=True,
                timeout=NVIDIA_SMI_TIMEOUT_SECONDS,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        lines = completed.stdout.strip().splitlines()
        if not lines:
            return None
        fields = [text.strip() for text in lines[0].split(",")]
        if len(fields) != 5:
            return None
        pstate, sm_clock, memory_clock, temperature, power = fields
        return {
            "elapsed_s": time.perf_counter() - self.start_time,
            "pstate": pstate,
            "sm_clock_mhz": parse_number(sm_clock),
            "memory_clock_mhz": parse_number(memory_clock),
            "temperature_c": parse_number(temperature),
            "power_w": parse_number(power),
        }


def run_command(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_SECONDS,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def env_info(dtype: torch.dtype = torch.float32) -> dict:
    gpu_name = None
    compute_capability = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        compute_capability = f"{major}.{minor}"
    driver_version = run_command(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    git_commit = run_command(["git", "rev-parse", "HEAD"])
    git_status = run_command(["git", "status", "--porcelain"])
    return {
        "gpu_name": gpu_name,
        "compute_capability": compute_capability,
        "driver_version": driver_version,
        "torch_cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "transformers_version": package_version("transformers"),
        "python_version": platform.python_version(),
        "cpu_threads": torch.get_num_threads(),
        "dtype": str(dtype),
        "git_commit": git_commit,
        "git_dirty": bool(git_status),
        "utc_time": datetime.now(timezone.utc).isoformat(),
    }


def save_json(data: dict, folder: str | Path, name: str, dtype: torch.dtype = torch.float32) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = folder / f"{name}_{timestamp}.json"
    payload = {"env": env_info(dtype), "data": data}
    with open(path, "w") as file:
        json.dump(payload, file, indent=2)
    return path


def load_json(path: str | Path) -> dict:
    with open(path) as file:
        payload = json.load(file)
    return payload


def read_path(data: dict, dotted_path: str) -> object:
    value = data
    for key in dotted_path.split("."):
        value = value[key]
    return value


def chart_path(json_path: Path, chart_name: str) -> Path:
    return json_path.with_name(f"{json_path.stem}_{chart_name}.png")


def style_axes(axes: plt.Axes, x_label: str, y_label: str, title: str) -> None:
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    axes.set_title(title)
    axes.grid(True, color=GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)


def plot_lines(
    json_path: str | Path,
    lines: dict[str, tuple[str, str]],
    x_label: str,
    y_label: str,
    title: str,
    chart_name: str,
    log_y: bool = False,
) -> Path:
    json_path = Path(json_path)
    data = load_json(json_path)["data"]
    figure, axes = plt.subplots(figsize=(8, 5))
    for color, (label, (x_path, y_path)) in zip(SERIES_COLORS, lines.items()):
        x_values = read_path(data, x_path)
        y_values = read_path(data, y_path)
        axes.plot(x_values, y_values, label=label, color=color, linewidth=2)
    if log_y:
        axes.set_yscale("log")
    style_axes(axes, x_label, y_label, title)
    axes.legend(frameon=False)
    path = chart_path(json_path, chart_name)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def plot_bars(
    json_path: str | Path,
    bars: dict[str, str],
    y_label: str,
    title: str,
    chart_name: str,
) -> Path:
    json_path = Path(json_path)
    data = load_json(json_path)["data"]
    labels = list(bars)
    heights = [read_path(data, value_path) for value_path in bars.values()]
    figure, axes = plt.subplots(figsize=(6, 5))
    drawn_bars = axes.bar(labels, heights, color=SERIES_COLORS[0], width=0.6)
    axes.bar_label(drawn_bars, fmt="%.1f", padding=3)
    style_axes(axes, "", y_label, title)
    path = chart_path(json_path, chart_name)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def measure_copy_bandwidth(device: str | torch.device, size_mib: int = 512, repeats: int = 20) -> dict:
    num_elements = size_mib * BYTES_PER_MIB // FLOAT32_BYTES
    source = torch.ones(num_elements, dtype=torch.float32, device=device)
    destination = torch.empty_like(source)
    for _ in range(KERNEL_WARMUP_RUNS):
        destination.copy_(source)
    synchronize(device)

    bytes_per_copy = 2 * source.nbytes
    gb_per_s = []
    for _ in range(repeats):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        destination.copy_(source)
        end_event.record()
        end_event.synchronize()
        seconds = start_event.elapsed_time(end_event) / SECONDS_TO_MS
        gb_per_s.append(bytes_per_copy / seconds / BYTES_PER_GB)
    del source, destination
    return {
        "size_mib": size_mib,
        "bytes_per_copy": bytes_per_copy,
        "repeats": repeats,
        "median_gb_s": statistics.median(gb_per_s),
        "max_gb_s": max(gb_per_s),
        "gb_s_per_repeat": gb_per_s,
    }


def measure_matmul_tflops(device: str | torch.device, n: int = 4096, repeats: int = 10) -> dict:
    left = torch.randn(n, n, dtype=torch.float32, device=device)
    right = torch.randn(n, n, dtype=torch.float32, device=device)
    for _ in range(KERNEL_WARMUP_RUNS):
        left @ right
    synchronize(device)

    flops_per_matmul = 2 * n**3
    tflops = []
    for _ in range(repeats):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        left @ right
        end_event.record()
        end_event.synchronize()
        seconds = start_event.elapsed_time(end_event) / SECONDS_TO_MS
        tflops.append(flops_per_matmul / seconds / FLOPS_PER_TFLOP)
    del left, right
    return {
        "n": n,
        "flops_per_matmul": flops_per_matmul,
        "repeats": repeats,
        "median_tflops": statistics.median(tflops),
        "max_tflops": max(tflops),
        "tflops_per_repeat": tflops,
    }


def weight_bytes_per_decode_step(weights: dict[str, torch.Tensor], config: Config) -> dict:
    embedding = weights["model.embed_tokens.weight"]
    layer_weights = sum(tensor.nbytes for name, tensor in weights.items() if name.startswith(LAYER_WEIGHT_PREFIX))
    final_norm = weights["model.norm.weight"].nbytes
    lm_head = embedding.nbytes
    embedding_lookup = config.hidden_size * embedding.element_size()
    return {
        "layer_weights": layer_weights,
        "final_norm": final_norm,
        "lm_head": lm_head,
        "embedding_lookup": embedding_lookup,
        "total": layer_weights + final_norm + lm_head + embedding_lookup,
    }


def decode_step_bytes(weight_bytes_total: int, kv_bytes_per_token: int, context_len: int) -> dict:
    kv_read = kv_bytes_per_token * context_len
    kv_write = kv_bytes_per_token
    return {
        "weights": weight_bytes_total,
        "kv_read": kv_read,
        "kv_write": kv_write,
        "total": weight_bytes_total + kv_read + kv_write,
    }


def decode_step_flops(config: Config, num_new: int, context_len: int, lm_head_rows: int) -> dict:
    query_width = config.num_heads * config.head_dim
    kv_width = config.num_kv_heads * config.head_dim
    attention_projection_elements = 2 * config.hidden_size * query_width + 2 * config.hidden_size * kv_width
    mlp_elements = 3 * config.hidden_size * config.intermediate_size
    linear_elements = config.num_layers * (attention_projection_elements + mlp_elements)

    linear = 2 * linear_elements * num_new
    attention = config.num_layers * 2 * 2 * config.num_heads * config.head_dim * num_new * context_len
    lm_head = 2 * config.vocab_size * config.hidden_size * lm_head_rows
    return {
        "linear": linear,
        "attention": attention,
        "lm_head": lm_head,
        "total": linear + attention + lm_head,
    }
