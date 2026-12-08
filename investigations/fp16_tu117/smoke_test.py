import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
ids = tok("Explain how a GPU works. " * 40, return_tensors="pt").to("cuda")
L = ids.input_ids.shape[1]
print("prompt tokens:", L)

def timed_generate(model, n_new):
    torch.cuda.synchronize(); t = time.perf_counter()
    out = model.generate(**ids, max_new_tokens=n_new, min_new_tokens=n_new,
                         do_sample=False)            # greedy, fixed length
    torch.cuda.synchronize()
    return time.perf_counter() - t, out

for dtype in [torch.float16, torch.float32]:
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to("cuda")
    n = sum(p.numel() for p in model.parameters())
    print(f"\n=== {dtype} ===")
    print(f"params {n/1e6:.0f}M -> expected weights {n*model.dtype.itemsize/1e9:.2f} GB")
    print(f"allocated {torch.cuda.memory_allocated()/1e9:.2f} GB | "
          f"reserved {torch.cuda.memory_reserved()/1e9:.2f} GB")
    timed_generate(model, 5)                    # warm-up
    t1, _ = timed_generate(model, 1)            # ~ prefill time
    t65, out = timed_generate(model, 65)
    decode = (t65 - t1) / 64
    print(f"prefill ~{t1*1000:.0f} ms | decode {decode*1000:.1f} ms/token "
          f"({1/decode:.0f} tokens/s)")
    print(f"peak allocated {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print("output:", repr(tok.decode(out[0, L:L+20])))
    del model; torch.cuda.empty_cache()         # free GPU memory before next dtype
