# ⚒️ MLX Forge — LinkedIn Post Generator

> [!IMPORTANT]
> **Privacy First**: This project is built to run entirely on your local machine. Your data, fine-tuned adapters, and model weights never leave your Apple Silicon hardware.

A professional, local-first pipeline to fine-tune Large Language Models (LLMs) on your Mac, optimized for high-performance narrative generation.

| Component | Technology |
|---|---|
| **Core Framework** | [Apple MLX](https://github.com/ml-explore/mlx) (Optimized for Apple Silicon) |
| **Base Model** | [Llama-3.2-3B-Instruct](https://llama.meta.com/) (4-bit Quantized) |
| **Fine-tuning** | LoRA (Low-Rank Adaptation) |
| **Interface** | [Streamlit](https://streamlit.io/) Web UI + CLI |
| **Data Gen** | Google Gemini (Optional for synthetic data) |

---

## 📁 Project Structure

```text
mlx_forge/
├── ui.py                 # Streamlit Web UI (One-stop-shop)
├── data_prep.py          # Synthetic data generator (Gemini powered)
├── generate.py           # CLI Inference / Generation script
├── training/
│   └── fine_tune.sh      # Optimized MLX-LM training shell script
├── data/                 # Training and Validation datasets (JSONL)
├── adapters/             # Generated LoRA adapters (Auto-created)
├── requirements.txt      # Python dependencies
├── .env.example          # Template for API keys
└── LICENSE               # MIT License (Kunal Pai)
```

---

## 🚀 Quick Start

### 1. Prerequisites
- **Hardware**: Mac with **Apple Silicon** (M-series).
- **OS**: macOS 13.5+ recommended.
- **Python**: 3.10 or higher.

### 2. Install Dependencies

```bash
git clone https://github.com/yourusername/mlx-forge.git
cd mlx-forge
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Launch the UI (Recommended)
The easiest way to manage your dataset, training, and testing is via the web interface:
```bash
streamlit run ui.py
```

### 4. Synthetic Data Generation (Optional)
If you need to expand your dataset, add your `GEMINI_API_KEY` to a `.env` file and run:
```bash
python data_prep.py --count 100
```

---

## 🧠 Architecture

```text
                  ┌─────────────────────────┐
  Raw Thoughts ──►│      data_prep.py       │ (Optional)
  (Mundane)       │  Gemini API (Cloud)     │
                  └────────────┬────────────┘
                               │
                               ▼
                  ┌─────────────────────────┐
  Training Data ──►│   MLX Fine-tuning     │ (Local)
  (JSONL)         │  LoRA / Llama-3.2-3B    │
                  └────────────┬────────────┘
                               │
                               ▼
                  ┌─────────────────────────┐
  User Input   ──►│      Inference          │ (Local)
  (Technical)     │  Base Model + Adapters  │
                  └────────────┬────────────┘
                               │
                               ▼
                  High-Impact LinkedIn Post
                  (Serious, Funny, Dramatic)
```

---

## ⚙️ Configuration

Copy `.env.example` to `.env` if you plan to use synthetic data generation:

| Variable | Description |
|---|---|
| `GEMINI_API_KEY` | Your Google AI Studio API key |
| `GEMINI_MODEL` | Default: `gemini-2.0-flash` |

---

## 📝 Usage Examples

### CLI Generation
Once trained, generate content directly from the terminal:
```bash
python generate.py \
  --model "mlx-community/Llama-3.2-3B-Instruct-4bit" \
  --instruction "Convert to a DRAMATIC LinkedIn post" \
  --input "I fixed a minor bug in the production database."
```

### Manual Fine-tuning
```bash
cd training
chmod +x fine_tune.sh
./fine_tune.sh
```

---

## 📜 License
This project is licensed under the **MIT License**. See the `LICENSE` file for details. (c) 2026 Kunal Pai.

---

## 🙏 Acknowledgements
- **Apple MLX Team**: For making high-performance local AI possible on Mac.
- **Meta AI**: For the incredible Llama series of models.
