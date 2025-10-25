#!/bin/bash
set -e

echo "=================================================="
echo "� Installing Gemma 3 1B INT4 GGUF Local CLI (Ubuntu 22.04)"
echo "=================================================="

# 1️⃣ Update & dependencies
sudo apt update -y
sudo apt install -y git build-essential wget python3 python3-venv python3-pip cmake

# 2️⃣ Working directory
mkdir -p ~/gemma
cd ~/gemma

# 3️⃣ Clone llama.cpp (engine)
if [ ! -d "llama.cpp" ]; then
  echo "� Cloning llama.cpp..."
  git clone https://github.com/ggerganov/llama.cpp
else
  echo "✅ llama.cpp already exists."
fi

# 4️⃣ Build with CMake
cd llama.cpp
mkdir -p build
cd build
cmake ..
cmake --build . --config Release
cd ~/gemma

# 5️⃣ Download model (Gemma 3 1B INT4 GGUF)
mkdir -p models/gemma
cd models/gemma
MODEL_URL="https://huggingface.co/TheBloke/gemma-1b-it-GGUF/resolve/main/gemma-1b-it-Q4_K_M.gguf"

if [ ! -f "gemma-1b-it-Q4_K_M.gguf" ]; then
  echo "⬇️  Downloading Gemma 3 1B INT4 model (~750MB)..."
  wget -q --show-progress $MODEL_URL
else
  echo "✅ Model already exists."
fi
cd ~/gemma

# 6️⃣ Setup Python environment
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install llama-cpp-python

# 7️⃣ Create interactive CLI Python script
cat > gemma_cli.py <<'EOF'
#!/usr/bin/env python3
from llama_cpp import Llama

MODEL_PATH = "models/gemma/gemma-1b-it-Q4_K_M.gguf"

def main():
    print("=====================================================")
    print("� Gemma 3 1B INT4 (local CPU inference)")
    print("� Ketik pertanyaanmu di bawah (ketik 'exit' untuk keluar)")
    print("=====================================================\n")

    llm = Llama(model_path=MODEL_PATH, n_threads=4)

    while True:
        try:
            prompt = input("> ").strip()
            if prompt.lower() in ["exit", "quit"]:
                print("� Bye!")
                break
            if not prompt:
                continue

            output = llm(prompt, max_tokens=256, temperature=0.7)
            text = output["choices"][0]["text"].strip()
            print(f"\n� {text}\n")

        except KeyboardInterrupt:
            print("\n� Dihentikan oleh user.")
            break
        except Exception as e:
            print(f"⚠️ Error: {e}")
            break

if __name__ == "__main__":
    main()
EOF

chmod +x gemma_cli.py

echo "=================================================="
echo "✅ Gemma 3 1B CLI Installation Completed!"
echo "To start interactive mode:"
echo "--------------------------------------------------"
echo "cd ~/gemma"
echo "source venv/bin/activate"
echo "python gemma_cli.py"
echo "--------------------------------------------------"
echo "� Ketik pertanyaanmu dan tekan Enter."
echo "Ketik 'exit' untuk keluar."
echo "=================================================="
