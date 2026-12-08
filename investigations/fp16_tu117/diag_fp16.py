import time, torch
from torch.profiler import profile, ProfilerActivity

def tflops(dtype, n, iters=10):
    a = torch.randn(n, n, dtype=dtype, device="cuda")
    b = torch.randn(n, n, dtype=dtype, device="cuda")
    for _ in range(3): a @ b
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(iters): a @ b
    torch.cuda.synchronize()
    return 2 * n**3 / ((time.perf_counter() - t) / iters) / 1e12

print("--- tests A, B, C (FP16 measured FIRST each time) ---")
for lib in ["cublas", "cublaslt"]:
    torch.backends.cuda.preferred_blas_library(lib)
    for n in [1024, 2048, 4096]:
        h = tflops(torch.float16, n)
        f = tflops(torch.float32, n)
        print(f"{lib:9} n={n:5}   fp16 {h:5.2f}   fp32 {f:5.2f}  TFLOPS")

print("--- test D: which GPU kernel actually runs ---")
torch.backends.cuda.preferred_blas_library("cublas")
for dt in [torch.float32, torch.float16]:
    a = torch.randn(4096, 4096, dtype=dt, device="cuda")
    b = torch.randn(4096, 4096, dtype=dt, device="cuda")
    a @ b; torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        a @ b; torch.cuda.synchronize()
    print(dt)
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=3))
