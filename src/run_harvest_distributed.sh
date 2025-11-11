#!/bin/bash
# Distributed activation harvesting script
# This uses accelerate to distribute activation extraction across multiple GPUs

echo "=========================================="
echo "MindEye2 Activation Harvesting (Distributed)"
echo "=========================================="

# Default values
NUM_GPUS=${1:-4}
CONFIG=${2:-config.yaml}

echo "Configuration:"
echo "  Number of GPUs: $NUM_GPUS"
echo "  Config file: $CONFIG"
echo ""

# Check if accelerate is configured
if [ ! -f "$HOME/.cache/huggingface/accelerate/default_config.yaml" ]; then
    echo "⚠️  Accelerate not configured. Running 'accelerate config'..."
    echo "   Please select: multi-GPU, no distributed, fp16"
    accelerate config
fi

echo "Starting distributed activation extraction..."
echo "This may take 30-60 minutes depending on dataset size."
echo ""

# Run with accelerate
accelerate launch \
    --num_processes=$NUM_GPUS \
    --mixed_precision=fp16 \
    harvest_prior_activations.py \
    --config $CONFIG

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✅ Activation extraction complete!"
    echo "=========================================="
else
    echo ""
    echo "=========================================="
    echo "❌ Activation extraction failed!"
    echo "=========================================="
    exit 1
fi
