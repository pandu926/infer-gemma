"""
Gemma 3 1B - Optimal Configuration
Optimized for AMD EPYC 8-Core CPU
"""

import os

# System specs detected
CPU_CORES = 8
RAM_GB = 19.54

# Optimal settings (80% CPU usage)
OPTIMAL_THREADS = 6  # 75% of 8 cores for stability
CONTEXT_WINDOW = 4096  # Doubled from default for better context
BATCH_SIZE = 512  # Optimal batch size for prompt processing

# Model settings
MODEL_PATH = "models/gemma/gemma-3-1b-it-Q4_K_M.gguf"

# Inference defaults
DEFAULT_MAX_TOKENS = 200  # Reduced from 256 for faster response
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_TOP_K = 40
DEFAULT_REPEAT_PENALTY = 1.1

# Performance optimizations
USE_MLOCK = True  # Lock model in RAM (requires sufficient RAM)
USE_MMAP = True   # Memory-map model file for faster loading

# Web server
WEB_HOST = "0.0.0.0"
WEB_PORT = 5000

# Display configuration
def print_config():
    print("=" * 60)
    print("GEMMA 3 1B - OPTIMAL CONFIGURATION")
    print("=" * 60)
    print(f"CPU Cores Available: {CPU_CORES}")
    print(f"CPU Threads Used: {OPTIMAL_THREADS} ({(OPTIMAL_THREADS/CPU_CORES)*100:.0f}%)")
    print(f"RAM Available: {RAM_GB:.2f} GB")
    print(f"Context Window: {CONTEXT_WINDOW}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Default Max Tokens: {DEFAULT_MAX_TOKENS}")
    print("=" * 60)
    print()

if __name__ == "__main__":
    print_config()
