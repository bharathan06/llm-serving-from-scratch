import time, torch
from torch.profiler import profile, ProfilerActivity

n = 4096
a = torch.randn(n, n, dtype=torch.float16, device="cuda")
b = torch.randn(n, n, dtype=torch.float16, device="cuda")
ref = a.float() @ b.float()                       # FP32 reference answer

def run(fp16_acc):
    torch.backends.cuda.matmul.allow_fp16_accumulation = fp16_acc
    for _ in range(3): a @ b                       # warm-up
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(10): c = a @ b
    torch.cuda.synchronize()
    tf = 2 * n**3 / ((time.perf_counter() - t) / 10) / 1e12
    err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        a @ b; torch.cuda.synchronize()
    kernel = [e.key for e in prof.key_averages() if "gemm" in e.key.lower()]
    print(f"FP16 adding-up={fp16_acc!s:5}  {tf:5.2f} TFLOPS  "
          f"max relative error {err:.1e}  kernel {kernel}")

run(False)   # PyTorch default: add up in FP32
run(True)    # add up in FP16
