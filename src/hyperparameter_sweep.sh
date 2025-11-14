#!/bin/bash
# Hyperparameter sweep script for SAE training using SLURM job arrays

set -e

BASE_DIR="/mnt/polished-lake/home/alowet/MindEyeV2/src"
CONFIG_FILE="${BASE_DIR}/config.yaml"
SLURM_LOG_DIR="/mnt/polished-lake/home/alowet/slurm_logs"
SLURM_SCRIPT_DIR="${BASE_DIR}/slurm_jobs"

# # Hyperparameter values
# LEARNING_RATES=(5e-5 3e-4 1e-2 1e-1)
# K_VALUES=(16 32 64)
# EXPANSION_FACTORS=(4 8 16)
LEARNING_RATES=(1e-4)
K_VALUES=(16)
EXPANSION_FACTORS=(4)

# Create directories
mkdir -p "${SLURM_LOG_DIR}" "${SLURM_SCRIPT_DIR}"

# Generate all combinations
COMBINATIONS=()
for lr in "${LEARNING_RATES[@]}"; do
    for k in "${K_VALUES[@]}"; do
        for exp in "${EXPANSION_FACTORS[@]}"; do
            COMBINATIONS+=("${lr} ${k} ${exp}")
        done
    done
done

TOTAL=${#COMBINATIONS[@]}
echo "Generated ${TOTAL} hyperparameter combinations"

# Create SLURM job array script
TIMESTAMP=$(date +%s)
JOB_SCRIPT="${SLURM_SCRIPT_DIR}/sae_sweep_${TIMESTAMP}.sh"

# Build combinations array as a string for embedding
COMBINATIONS_STR="("
for combo in "${COMBINATIONS[@]}"; do
    COMBINATIONS_STR+="\"${combo}\" "
done
COMBINATIONS_STR+=")"

cat > "${JOB_SCRIPT}" << EOF
#!/bin/bash
#SBATCH --job-name=sae_sweep
#SBATCH --output=${SLURM_LOG_DIR}/sae_sweep_%A_%a.out
#SBATCH --error=${SLURM_LOG_DIR}/sae_sweep_%A_%a.err
#SBATCH --array=1-${TOTAL}
#SBATCH --partition=h200-reserved
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00

export PYTHONPATH='${BASE_DIR}'
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
cd ${BASE_DIR}

# Combinations array
COMBINATIONS=${COMBINATIONS_STR}

# Get hyperparameters for this array task
LINE=\${COMBINATIONS[\$((SLURM_ARRAY_TASK_ID - 1))]}
read -r LR K EXP <<< "\$LINE"

echo "Task \${SLURM_ARRAY_TASK_ID}: lr=\${LR}, k=\${K}, exp=\${EXP}"

python train_prior_sae.py --config ${CONFIG_FILE} \\
    --learning-rate \${LR} \\
    --k \${K} \\
    --expansion-factor \${EXP}
EOF

chmod +x "${JOB_SCRIPT}"

echo "Submitting job array with ${TOTAL} tasks..."
sbatch "${JOB_SCRIPT}"

echo "Done! Monitor with: squeue -u \$USER"
