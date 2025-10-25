#!/usr/bin/env python3
"""
Extreme optimization test - trying to push limits
Testing various configurations to see max possible speed
"""

import time
from llama_cpp import Llama

MODEL_PATH = "models/gemma/gemma-3-1b-it-Q4_K_M.gguf"

def test_config(name, **kwargs):
    """Test a specific configuration"""
    print(f"\n{'='*70}")
    print(f"Testing: {name}")
    print(f"Config: {kwargs}")
    print('='*70)

    try:
        start_load = time.time()
        llm = Llama(model_path=MODEL_PATH, verbose=False, **kwargs)
        load_time = time.time() - start_load

        # Warmup
        llm("test", max_tokens=5)

        # Test short response
        start = time.time()
        output = llm("What is 2+2?", max_tokens=50, temperature=0.0)
        elapsed = time.time() - start

        tokens_per_sec = 50 / elapsed if elapsed > 0 else 0

        print(f"✓ Load Time: {load_time:.2f}s")
        print(f"✓ Inference Time: {elapsed:.2f}s")
        print(f"✓ Speed: {tokens_per_sec:.1f} tokens/sec")

        return tokens_per_sec

    except Exception as e:
        print(f"✗ Failed: {e}")
        return 0

def main():
    print("="*70)
    print("EXTREME OPTIMIZATION TEST - Pushing CPU Limits")
    print("="*70)

    configs = [
        # Current optimal
        ("Current Optimal (4 threads)", {
            "n_threads": 4,
            "n_ctx": 2048,
            "n_batch": 512,
            "use_mlock": True,
            "use_mmap": True
        }),

        # All cores
        ("All 8 Threads", {
            "n_threads": 8,
            "n_ctx": 2048,
            "n_batch": 512,
            "use_mlock": True,
            "use_mmap": True
        }),

        # Minimal context
        ("Minimal Context (512)", {
            "n_threads": 4,
            "n_ctx": 512,
            "n_batch": 256,
            "use_mlock": True,
            "use_mmap": True
        }),

        # Large batch
        ("Large Batch (1024)", {
            "n_threads": 4,
            "n_ctx": 2048,
            "n_batch": 1024,
            "use_mlock": True,
            "use_mmap": True
        }),

        # Minimal everything
        ("Ultra Minimal", {
            "n_threads": 2,
            "n_ctx": 256,
            "n_batch": 128,
            "use_mlock": False,
            "use_mmap": True
        }),

        # Maximum threads + batch
        ("Maximum (8 threads, 2048 batch)", {
            "n_threads": 8,
            "n_ctx": 2048,
            "n_batch": 2048,
            "use_mlock": True,
            "use_mmap": True
        }),
    ]

    results = []
    for name, config in configs:
        speed = test_config(name, **config)
        results.append((name, speed))
        time.sleep(1)  # Cool down

    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print(f"{'Configuration':<40} {'Speed (tok/s)':<15}")
    print("-"*70)

    for name, speed in sorted(results, key=lambda x: x[1], reverse=True):
        status = "🚀" if speed > 15 else "✓" if speed > 10 else "→"
        print(f"{status} {name:<38} {speed:.1f}")

    max_speed = max(results, key=lambda x: x[1])
    print("\n" + "="*70)
    print(f"FASTEST: {max_speed[0]}")
    print(f"Speed: {max_speed[1]:.1f} tokens/second")
    print("="*70)

    # Reality check
    print("\n" + "="*70)
    print("REALITY CHECK: Can we reach 50 tokens/sec?")
    print("="*70)
    print(f"Current Max: {max_speed[1]:.1f} tokens/sec")
    print(f"Target: 50 tokens/sec")
    print(f"Gap: {50 - max_speed[1]:.1f} tokens/sec")

    if max_speed[1] >= 50:
        print("\n✓ TARGET ACHIEVED! 🎉")
    elif max_speed[1] >= 30:
        print("\n→ Close, but CPU-only inference has limits")
        print("  Consider: GPU acceleration or smaller model")
    else:
        print("\n✗ NOT POSSIBLE with CPU-only inference")
        print("\n  Why CPU-only can't reach 50 tok/s:")
        print("  • Memory bandwidth limitation")
        print("  • No parallel matrix operations like GPU")
        print("  • Model size (1B params) requires significant compute")
        print("\n  Options to reach 50+ tok/s:")
        print("  1. Use GPU (CUDA/ROCm) - 10-50x faster")
        print("  2. Use smaller model (100M-500M params)")
        print("  3. Use quantized INT8/INT4 with GPU")
        print("  4. Use specialized inference servers (vLLM, TGI)")

    print("="*70)

if __name__ == "__main__":
    main()
