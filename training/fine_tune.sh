#!/bin/bash

# MLX Forge - LinkedIn Post Generator
# Optimized for Apple Silicon (M-series GPUs)

MODEL_NAME="mlx-community/Llama-3.2-3B-Instruct-4bit"
DATA_DIR="data/"
ITERATIONS=100
BATCH_SIZE=2
NUM_LAYERS=8
MAX_SEQ_LENGTH=512

echo "⚒️ Starting MLX Forge fine-tuning..."
echo "Model: $MODEL_NAME"
echo "Data: $DATA_DIR"
echo "Batch Size: $BATCH_SIZE"
echo "Layers: $NUM_LAYERS"

python3 -m mlx_lm lora \
    --model "$MODEL_NAME" \
    --train \
    --data "$DATA_DIR" \
    --iters "$ITERATIONS" \
    --batch-size "$BATCH_SIZE" \
    --num-layers "$NUM_LAYERS" \
    --max-seq-length "$MAX_SEQ_LENGTH" \
    --grad-checkpoint \
    --adapter-path "adapters/"

if [ $? -eq 0 ]; then
    echo "✅ Fine-tuning complete! Adapters saved to adapters/"
else
    echo "❌ Fine-tuning failed."
    exit 1
fi
