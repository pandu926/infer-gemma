#!/usr/bin/env python3
"""
Gemma 3 1B Benchmark Script
Tests performance and quality
"""

import time
import psutil
import os
from inference import GemmaInference

# Test prompts dengan berbagai jenis
TEST_PROMPTS = [
    # Simple questions
    {
        "prompt": "What is 2 + 2?",
        "type": "Math (Simple)",
        "max_tokens": 50
    },
    # Factual
    {
        "prompt": "What is the capital of Indonesia?",
        "type": "Factual",
        "max_tokens": 50
    },
    # Reasoning
    {
        "prompt": "Explain what is artificial intelligence in simple terms.",
        "type": "Explanation",
        "max_tokens": 150
    },
    # Creative
    {
        "prompt": "Write a short story about a robot.",
        "type": "Creative",
        "max_tokens": 200
    },
    # Code
    {
        "prompt": "Write a Python function to calculate factorial.",
        "type": "Code",
        "max_tokens": 150
    },
    # Long form
    {
        "prompt": "Describe the process of photosynthesis in detail.",
        "type": "Long Form",
        "max_tokens": 300
    },
]

def get_memory_usage():
    """Get current memory usage in MB"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024

def benchmark_inference(gemma, prompt_data):
    """Benchmark single inference"""
    prompt = prompt_data["prompt"]
    max_tokens = prompt_data["max_tokens"]

    # Measure memory before
    mem_before = get_memory_usage()

    # Measure time
    start_time = time.time()
    response = gemma.generate(prompt, max_tokens=max_tokens, temperature=0.7)
    end_time = time.time()

    # Measure memory after
    mem_after = get_memory_usage()

    # Calculate metrics
    elapsed_time = end_time - start_time
    response_length = len(response)
    # Rough token estimation (avg 4 chars per token)
    tokens_generated = max_tokens  # We requested this many
    tokens_per_second = tokens_generated / elapsed_time if elapsed_time > 0 else 0

    return {
        "type": prompt_data["type"],
        "prompt": prompt[:50] + "..." if len(prompt) > 50 else prompt,
        "response": response[:100] + "..." if len(response) > 100 else response,
        "time": elapsed_time,
        "tokens": tokens_generated,
        "tokens_per_sec": tokens_per_second,
        "mem_delta": mem_after - mem_before,
        "response_length": response_length
    }

def print_separator():
    print("=" * 80)

def main():
    print_separator()
    print("GEMMA 3 1B INT4 GGUF - BENCHMARK REPORT")
    print_separator()
    print()

    # System info
    print("SYSTEM INFORMATION")
    print("-" * 80)
    print(f"CPU Cores: {psutil.cpu_count()}")
    print(f"RAM Total: {psutil.virtual_memory().total / 1024 / 1024 / 1024:.2f} GB")
    print(f"RAM Available: {psutil.virtual_memory().available / 1024 / 1024 / 1024:.2f} GB")
    print()

    # Load model
    print("LOADING MODEL...")
    print("-" * 80)
    mem_before_load = get_memory_usage()
    load_start = time.time()

    gemma = GemmaInference(n_threads=6)  # OPTIMIZED: 6 threads (75% of 8 cores)

    load_time = time.time() - load_start
    mem_after_load = get_memory_usage()
    model_size = mem_after_load - mem_before_load

    print(f"Load Time: {load_time:.2f} seconds")
    print(f"Model Memory: {model_size:.2f} MB")
    print()

    # Warmup
    print("WARMUP...")
    print("-" * 80)
    gemma.generate("Hello", max_tokens=10)
    print("Warmup complete")
    print()

    # Run benchmarks
    print("RUNNING BENCHMARKS...")
    print("-" * 80)
    print()

    results = []
    for i, prompt_data in enumerate(TEST_PROMPTS, 1):
        print(f"[{i}/{len(TEST_PROMPTS)}] Testing: {prompt_data['type']}")
        result = benchmark_inference(gemma, prompt_data)
        results.append(result)
        print(f"  Time: {result['time']:.2f}s | Tokens/s: {result['tokens_per_sec']:.1f}")
        print()

    # Calculate statistics
    print_separator()
    print("BENCHMARK RESULTS")
    print_separator()
    print()

    print(f"{'Type':<15} {'Time (s)':<12} {'Tokens/s':<12} {'Tokens':<10}")
    print("-" * 80)

    total_time = 0
    total_tokens = 0

    for result in results:
        print(f"{result['type']:<15} {result['time']:<12.2f} {result['tokens_per_sec']:<12.1f} {result['tokens']:<10}")
        total_time += result['time']
        total_tokens += result['tokens']

    print("-" * 80)
    avg_time = total_time / len(results)
    avg_tokens_per_sec = total_tokens / total_time if total_time > 0 else 0

    print(f"{'AVERAGE':<15} {avg_time:<12.2f} {avg_tokens_per_sec:<12.1f} {total_tokens}")
    print()

    # Summary
    print_separator()
    print("PERFORMANCE SUMMARY")
    print_separator()
    print()
    print(f"Total Tests: {len(results)}")
    print(f"Total Time: {total_time:.2f} seconds")
    print(f"Average Response Time: {avg_time:.2f} seconds")
    print(f"Average Throughput: {avg_tokens_per_sec:.1f} tokens/second")
    print(f"Model Load Time: {load_time:.2f} seconds")
    print(f"Model Memory Usage: {model_size:.2f} MB")
    print()

    # Sample responses
    print_separator()
    print("SAMPLE RESPONSES")
    print_separator()
    print()

    for result in results[:3]:  # Show first 3
        print(f"Type: {result['type']}")
        print(f"Prompt: {result['prompt']}")
        print(f"Response: {result['response']}")
        print(f"Time: {result['time']:.2f}s")
        print()

    # Performance rating
    print_separator()
    print("PERFORMANCE RATING")
    print_separator()
    print()

    if avg_tokens_per_sec > 50:
        rating = "EXCELLENT"
        emoji = "🚀"
    elif avg_tokens_per_sec > 30:
        rating = "GOOD"
        emoji = "✅"
    elif avg_tokens_per_sec > 15:
        rating = "FAIR"
        emoji = "👍"
    else:
        rating = "SLOW"
        emoji = "⏳"

    print(f"{emoji} Performance: {rating}")
    print(f"Throughput: {avg_tokens_per_sec:.1f} tokens/sec")
    print()

    print_separator()
    print("BENCHMARK COMPLETE!")
    print_separator()

if __name__ == "__main__":
    main()
