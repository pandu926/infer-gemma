# Gemma 3 1B INT4 GGUF - CPU Inference

Setup lengkap untuk menjalankan Gemma 3 1B dengan quantization INT4 (GGUF format) di CPU saja.

## Informasi Setup

- **Model**: Gemma 3 1B Instruction-Tuned
- **Quantization**: Q4_K_M (INT4)
- **Ukuran Model**: ~769 MB
- **Framework**: llama-cpp-python
- **Web Framework**: Flask
- **Python**: 3.10+

## Struktur Direktori

```
/root/gemma/
├── models/gemma/
│   └── gemma-3-1b-it-Q4_K_M.gguf    # Model GGUF
├── templates/
│   └── index.html                    # Web interface HTML
├── venv/                             # Python virtual environment
├── inference.py                      # Inference class & CLI
├── app.py                           # Flask web application
├── run_web.sh                       # Script untuk web interface
├── run_cli.sh                       # Script untuk CLI
└── README.md                        # Dokumentasi ini
```

## Cara Menggunakan

### 1. Web Interface (Recommended)

Jalankan web interface untuk interaksi yang lebih mudah:

```bash
cd /root/gemma
./run_web.sh
```

Kemudian buka browser dan akses:
```
http://localhost:5000
```

**Fitur Web Interface:**
- Chat interface yang user-friendly
- Pengaturan max_tokens dan temperature
- Clear chat history
- Real-time response

### 2. CLI (Command Line)

Untuk interaksi via terminal:

```bash
cd /root/gemma
./run_cli.sh
```

Ketik pertanyaan Anda dan tekan Enter. Ketik `exit` untuk keluar.

### 3. Menggunakan sebagai Library

```python
from inference import GemmaInference

# Initialize model
gemma = GemmaInference()

# Generate response
response = gemma.generate(
    prompt="Apa itu artificial intelligence?",
    max_tokens=256,
    temperature=0.7
)

print(response)
```

## Parameter Inference

- **max_tokens**: Jumlah maksimal token yang dihasilkan (default: 256)
  - Rentang: 50 - 2048
  - Lebih tinggi = response lebih panjang

- **temperature**: Mengontrol kreativitas response (default: 0.7)
  - Rentang: 0.0 - 1.0
  - 0.0 = sangat deterministik
  - 1.0 = sangat kreatif/random

- **n_threads**: Jumlah CPU threads (default: 4)
  - Sesuaikan dengan jumlah core CPU Anda

## Kebutuhan Sistem

- **RAM**: Minimal 4GB (8GB recommended)
- **Storage**: ~1GB untuk model + dependencies
- **CPU**: Multi-core recommended
- **OS**: Linux, macOS, atau Windows

## Troubleshooting

### Model tidak load
Pastikan path model benar:
```bash
ls -lh /root/gemma/models/gemma/gemma-3-1b-it-Q4_K_M.gguf
```

### Web interface tidak bisa diakses
- Pastikan port 5000 tidak digunakan aplikasi lain
- Cek firewall settings
- Gunakan `0.0.0.0` untuk akses dari network lain

### Inference lambat
- Kurangi `max_tokens`
- Tingkatkan `n_threads` sesuai CPU cores
- Pastikan tidak ada aplikasi berat lain yang berjalan

## Tips Penggunaan

1. **Prompt yang baik**: Berikan instruksi yang jelas dan spesifik
2. **Temperature rendah (0.1-0.3)**: Untuk jawaban faktual dan konsisten
3. **Temperature tinggi (0.7-0.9)**: Untuk konten kreatif
4. **Max tokens**: Sesuaikan dengan kebutuhan panjang response

## Credits

- Model: Google Gemma Team
- GGUF Format: TheBloke, lmstudio-community
- Inference Engine: llama.cpp by ggerganov
- Python Bindings: llama-cpp-python
