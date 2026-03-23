import streamlit as st
import subprocess
import json
import os
import re
import time
from pathlib import Path

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="MLX Forge",
    page_icon="⚒️",
    layout="wide"
)

# --- STYLING ---
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
        font-weight: bold;
    }
    .stTextInput>div>div>input {
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# --- UTILS ---
def run_shell_command(cmd):
    """
    Runs a shell command and yields stdout/stderr line by line.
    """
    process = subprocess.Popen(
        cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=0
    )
    
    buffer = ""
    if process.stdout is not None:
        while True:
            char = process.stdout.read(1)
            if not char:
                if process.poll() is not None:
                    break
                continue
            
            if char in ["\n", "\r"]:
                if buffer.strip():
                    yield buffer.strip()
                buffer = ""
            else:
                buffer += char

    if buffer.strip():
        yield buffer.strip()
    return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, cmd)

def parse_tqdm_progress(line):
    # Match pattern: " 10%|█         | 5/50 [00:01<00:10,  4.20it/s]"
    match = re.search(r"(\d+)/(\d+)\s+\[", line)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        return current / total
    return None

def parse_training_progress(line, total_iters):
    # Match pattern: "Iter 20: Loss 1.345"
    match = re.search(r"Iter (\d+):", line)
    if match:
        current = int(match.group(1))
        return min(current / total_iters, 1.0)
    return None

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("# 🚀💥🧠")
    st.title("Settings")
    model_name = st.text_input("Base Model", value="mlx-community/Llama-3.2-3B-Instruct-4bit")
    iters = st.number_input("Training Iterations", value=100, step=50, help="More iterations = better learning, but takes longer.")
    batch_size = st.number_input("Batch Size", value=2, help="Lower batch size uses less memory. Try 1 if it crashes.")
    num_layers = st.number_input("Layers to Fine-tune", value=8, step=4, help="Lower = less memory used. Llama-3.2 usually has 28 layers.")
    max_seq_len = st.number_input("Max Sequence Length", value=512, step=128, help="Caps the length of training examples to save memory.")
    grad_checkpoint = st.checkbox("Gradient Checkpointing", value=True, help="Saves a lot of VRAM at the cost of slight slowdown.")
    
    st.divider()
    st.info("💡 Optimized for Apple Silicon (M-series) GPUs via MLX")

# --- MAIN APP ---
st.title("⚒️ MLX Forge")
st.markdown("### The LinkedIn Post Generator")
st.markdown("Fine-tune a Llama-3 model on your specific writing style directly on your Mac.")

tabs = st.tabs(["📊 Dataset", "🏋️ Training", "📝 Test Model"])

# --- TAB 1: DATASET ---
with tabs[0]:
    st.header("Dataset Overview")
    
    col1, col2 = st.columns(2)
    
    data_dir = Path("data")
    train_file = data_dir / "train.jsonl"
    valid_file = data_dir / "valid.jsonl"
    
    if train_file.exists():
        with open(train_file, 'r') as f:
            train_count = len(f.readlines())
        col1.metric("Training Examples", train_count)
    else:
        col1.warning("No train.jsonl found.")

    if valid_file.exists():
        with open(valid_file, 'r') as f:
            valid_count = len(f.readlines())
        col2.metric("Validation Examples", valid_count)
    else:
        col2.warning("No valid.jsonl found.")

    st.divider()
    st.subheader("Generate Synthetic Data")
    st.write("Use Gemini to automatically expand your dataset.")
    gen_count = st.slider("New Examples to Generate", 10, 200, 50)
    
    if st.button("🤖 Generate Data"):
        status = st.status("Generating synthetic data...", expanded=True)
        progress_bar = st.progress(0.0)
        log_placeholder = status.empty()
        logs = []
        
        try:
            cmd = f"python data_prep.py --count {gen_count}"
            for line in run_shell_command(cmd):
                logs.insert(0, line.strip())
                log_placeholder.code("\n".join(logs))
                progress = parse_tqdm_progress(line)
                if progress is not None:
                    progress_bar.progress(progress)
            
            status.update(label="✅ Generation complete!", state="complete", expanded=False)
            st.success(f"Generated {gen_count} examples successfully!")
            time.sleep(1)
            st.rerun()
        except Exception as e:
            status.update(label="❌ Generation failed", state="error")
            st.error(f"Generation failed: {str(e)}")

# --- TAB 2: TRAINING ---
with tabs[1]:
    st.header("Model Fine-tuning (LoRA)")
    st.write("This will use your Apple Silicon GPU to train 'adapter' layers for the base model.")
    
    if st.button("🔥 Start Training"):
        status = st.status("Initializing training...", expanded=True)
        progress_bar = st.progress(0.0)
        log_placeholder = status.empty()
        logs = []
        
        try:
            # We run the shell script, but with real-time logs
            # fine_tune.sh passes iterations from a variable, but let's override with UI value
            # Use the new non-deprecated command format
            cmd = (
                f"python3 -m mlx_lm lora "
                f"--model {model_name} "
                f"--train "
                f"--data data/ "
                f"--iters {iters} "
                f"--batch-size {batch_size} "
                f"--num-layers {num_layers} "
                f"--max-seq-length {max_seq_len} "
            )
            
            if grad_checkpoint:
                cmd += " --grad-checkpoint"
            
            for line in run_shell_command(cmd):
                logs.insert(0, line.strip())
                log_placeholder.code("\n".join(logs[:50])) # Limit to last 50 logs for performance
                progress = parse_training_progress(line, iters)
                if progress is not None:
                    progress_bar.progress(progress)
            
            status.update(label="✅ Training Complete!", state="complete", expanded=False)
            st.success("✅ Training Complete! Adapters saved to adapters/")
        except Exception as e:
            status.update(label="❌ Training Failed", state="error")
            st.error(f"❌ Training Failed: {str(e)}")

# --- TAB 3: TEST MODEL ---
with tabs[2]:
    st.header("Post Generator")
    st.write("Test your fine-tuned model (requires adapters/ directory)")
    
    instruction = st.selectbox("Style", ["ALL", "DRAMATIC", "SERIOUS", "FUNNY", "INSPIRATIONAL", "BOLD", "ENERGETIC"])
    user_input = st.text_area("Your Thought", placeholder="I had a bad day but I learned something...")
    
    if st.button("✨ Generate Post"):
        if not os.path.exists("adapters/"):
            st.error("No adapters/ directory found. Please train the model first!")
        else:
            styles_to_gen = ["DRAMATIC", "SERIOUS", "FUNNY", "INSPIRATIONAL", "BOLD", "ENERGETIC"] if instruction == "ALL" else [instruction]
            
            status = st.status(f"Generating posts...", expanded=True)
            for i, style in enumerate(styles_to_gen):
                status.write(f"🎨 Style: {style} ({i+1}/{len(styles_to_gen)})")
                
                # Call generate.py with the selected model
                cmd = f"python generate.py --model '{model_name}' --instruction 'Convert to a {style} LinkedIn post' --input '{user_input}'"
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
                
                if result.returncode == 0:
                    output = result.stdout.split("--- GENERATED POST ---")[-1].strip()
                    st.text_area(f"Final Post ({style})", value=output, height=200, key=f"output_{style}")
                else:
                    st.error(f"Generation failed for {style}: {result.stderr}")
            
            status.update(label="✅ All posts generated!", state="complete", expanded=False)

st.divider()
st.caption("Powered by Apple MLX")
