#!/usr/bin/env python3
"""
Gemma 3 1B INT4 GGUF Inference Script
CPU-only inference using llama-cpp-python
"""

from llama_cpp import Llama

# Model path
MODEL_PATH = "models/gemma/gemma-3-1b-it-Q4_K_M.gguf"

class GemmaInference:
    def __init__(self, model_path=MODEL_PATH, n_threads=4, n_ctx=2048):
        """
        Initialize Gemma model - OPTIMIZED for AMD EPYC 8 Cores

        Args:
            model_path: Path to GGUF model file
            n_threads: Number of CPU threads to use (default: 4 = OPTIMAL for this CPU)
            n_ctx: Context window size (default: 2048)
        """
        print(f"Loading model from {model_path}...")
        print(f"Using {n_threads} CPU threads (optimized for best performance)")
        self.llm = Llama(
            model_path=model_path,
            n_threads=n_threads,
            n_ctx=n_ctx,
            n_batch=512,  # Batch size for prompt processing
            verbose=False,
            use_mlock=True,  # Lock model in RAM for better performance
            use_mmap=True,   # Memory-map model file
        )
        print("Model loaded successfully!")

    def generate(self, prompt, max_tokens=256, temperature=0.7, top_p=0.9):
        """
        Generate text from prompt - OPTIMIZED

        Args:
            prompt: Input text prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 - 1.0)
            top_p: Nucleus sampling parameter

        Returns:
            Generated text string
        """
        output = self.llm(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=40,  # Top-k sampling for better quality
            repeat_penalty=1.1,  # Reduce repetition
            echo=False
        )
        return output["choices"][0]["text"].strip()

def main():
    """Interactive CLI for Gemma inference"""
    print("=" * 60)
    print("Gemma 3 1B INT4 (CPU Inference)")
    print("Ketik pertanyaan Anda (ketik 'exit' untuk keluar)")
    print("=" * 60)
    print()

    # Initialize model
    gemma = GemmaInference()

    while True:
        try:
            prompt = input("\n> ").strip()

            if prompt.lower() in ["exit", "quit", "keluar"]:
                print("Terima kasih!")
                break

            if not prompt:
                continue

            print("\nGenerating response...")
            response = gemma.generate(prompt)
            print(f"\nGemma: {response}")

        except KeyboardInterrupt:
            print("\n\nDihentikan oleh user.")
            break
        except Exception as e:
            print(f"\nError: {e}")
            break

if __name__ == "__main__":
    main()
