import platform, sys, time, torch

SYNC = "--no-sync" not in sys.argv

print("python", platform.python_version())
print("torch", torch.__version__, "| built with CUDA", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
p = torch.cuda.get_device_properties(0)
print(f"gpu: {p.name} | compute capability {p.major}.{p.minor} | "
      f"{p.total_memory/1e9:.2f} GB | {p.multi_processor_count} SMs")
print("GPU code in this build:", torch.cuda.get_arch_list())
print("synchronize:", "ON" if SYNC else "OFF (wrong on purpose)")

def sync(device):
    if device == "cuda" and SYNC:
        torch.cuda.synchronize()

def bench(dtype, device, n=4096, iters=10):
    a = torch.randn(n, n, dtype=dtype, device=device)
    b = torch.randn(n, n, dtype=dtype, device=device)
    for _ in range(3):                  # warm-up, not timed
        a @ b
    sync(device)
    t = time.perf_counter()
    for _ in range(iters):
        a @ b
    sync(device)
    dt = (time.perf_counter() - t) / iters
    tflops = 2 * n**3 / dt / 1e12        # n x n matmul = 2*n^3 operations
    print(f"{device:4} {str(dtype):14} {dt*1000:8.1f} ms  {tflops:8.2f} TFLOPS")

if SYNC:
    bench(torch.float32, "cpu", iters=3)
bench(torch.float32, "cuda")
bench(torch.float16, "cuda")
