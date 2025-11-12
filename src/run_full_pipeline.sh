#!/bin/bash
# Complete end-to-end pipeline for MindEye2 SAE training

echo "=========================================="
echo "MindEye2 SAE Training - Full Pipeline"
echo "=========================================="

# Configuration
NUM_GPUS=${1:-4}
CONFIG=${2:-config.yaml}

echo "Configuration:"
echo "  Number of GPUs: $NUM_GPUS"
echo "  Config file: $CONFIG"
echo ""

# Step 1: Extract activations
echo "STEP 1/2: Extracting activations..."
echo "=========================================="
bash run_harvest_distributed.sh $NUM_GPUS $CONFIG

if [ $? -ne 0 ]; then
    echo "❌ Activation extraction failed. Aborting."
    exit 1
fi

echo ""
echo "STEP 2/2: Training SAE..."
echo "=========================================="

# Step 2: Train SAE (distributed for speed)
bash run_train_sae_distributed.sh $NUM_GPUS $CONFIG

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "🎉 Full pipeline complete!"
    echo "=========================================="
    echo ""
    echo "Generated files:"
    echo "  - Activations: $(grep 'activations_dataset:' $CONFIG | awk '{print $2}')"
    echo "  - SAE checkpoint: sae_checkpoints/final_batch_topk_sae.pt"
    echo "  - Analysis plots: sae_checkpoints/sae_analysis.png"
    echo ""
else
    echo ""
    echo "=========================================="
    echo "❌ SAE training failed!"
    echo "=========================================="
    exit 1
fi
