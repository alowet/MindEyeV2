# Slurm Cluster Guide for MindEye2 SAE Training

This guide explains how to use the Slurm runner (`runner.py`) to submit MindEye2 SAE training jobs to a cluster.

## Quick Start

### 1. Configure Your Cluster

Edit `runner.py` lines 26-45 to match your cluster setup:

```python
SLURM_CONFIG = {
    "scratch_dir": "/tmp/slurm_jobs/mindeye2_sae",  # Temp directory for job files
    "default_partition": "gpu",  # Your GPU partition name (e.g., "h100", "a100")
    "default_account": None,  # Your SLURM account if required (e.g., "mylab")

    # Adjust resource requirements based on your cluster
    "harvest": {
        "cpus_per_task": "8",
        "mem": "64G",
        "time": "04:00:00",
    },
    # ... etc
}
```

### 2. Submit Jobs

```bash
# Full pipeline (recommended)
python runner.py pipeline --harvest-gpus 4 --train-gpus 4

# Or step by step
python runner.py harvest --distributed 4  # Step 1: Harvest activations
python runner.py train --gpus 4           # Step 2: Train SAE (after harvest completes)
```

### 3. Monitor Jobs

```bash
# Check job status
python runner.py status --job-id 12345

# View job logs
python runner.py logs --job-id 12345

# Cancel job if needed
python runner.py cancel --job-id 12345
```

## Commands

### Harvest Activations

Extract `prior_out` activations from MindEye2 model.

**Single GPU:**
```bash
python runner.py harvest
```

**Distributed (4 GPUs):**
```bash
python runner.py harvest --distributed 4
```

**Custom config:**
```bash
python runner.py harvest --distributed 4 --config custom_config.yaml
```

### Train SAE

Train TopK SAE on extracted activations.

**Single GPU:**
```bash
python runner.py train
```

**Multi-GPU DDP (4 GPUs):**
```bash
python runner.py train --gpus 4
```

### Full Pipeline

Submit both harvest and train with automatic dependency.

```bash
python runner.py pipeline --harvest-gpus 4 --train-gpus 4
```

This will:
1. Submit harvest job (4 GPUs)
2. Submit training job (4 GPUs) that waits for harvest to complete
3. Training starts automatically when harvest finishes

### Job Management

**Check status:**
```bash
python runner.py status --job-id 12345
```

**View logs:**
```bash
python runner.py logs --job-id 12345
```

**Cancel job:**
```bash
python runner.py cancel --job-id 12345
```

## Resource Requirements

### Activation Harvesting

| Component | Requirement | Notes |
|-----------|-------------|-------|
| GPU Memory | ~30GB | MindEye2 model + activations |
| RAM | 64GB | HDF5 data loading |
| Time | 2-4 hours | Depends on dataset size |
| GPUs | 1-8 | More GPUs = faster extraction |

### SAE Training

| Component | Single GPU | Multi-GPU (4) |
|-----------|------------|---------------|
| GPU Memory | ~12GB/GPU | ~12GB/GPU |
| RAM | 128GB | 256GB |
| Time | 1-2 hours | 20-30 min |
| Speedup | 1x | 2.5-3x |

## Configuration

### Cluster-Specific Settings

**Partition Names:**
Common partition names by cluster:
- Generic: `gpu`, `gpu-shared`
- NVIDIA: `h100`, `a100`, `v100`
- Academic clusters: `gpu_short`, `gpu_long`

Find yours with: `sinfo -o "%P %.6D %.6t %.6C %.6m %.10l"`

**Account Names:**
Some clusters require account specification:
```python
"default_account": "mylab"  # Your SLURM account
```

Find yours with: `sacctmgr show associations user=$USER format=Account%20`

**Resource Limits:**
Check your cluster's limits:
```bash
scontrol show partition <partition_name>
```

Adjust time limits accordingly:
```python
"harvest": {
    "time": "04:00:00",  # 4 hours
},
```

### Memory Requirements

**Harvesting:**
- Base MindEye2: ~30GB GPU
- Activation storage: ~5-10GB RAM per batch
- Recommended: 64GB RAM minimum

**Training:**
- SAE (13K features): ~8GB GPU
- Activation data loading: ~20GB RAM
- Batch processing: Scales with batch size
- Recommended: 128GB RAM minimum

**Multi-GPU:**
- Memory per GPU doesn't increase
- Total RAM should scale with number of GPUs
- Example: 4 GPUs → 256GB RAM

### Time Estimates

Based on MindEye2 Subject 01 (40 sessions, 30K tokens):

**Harvesting:**
- 1 GPU: ~60 min
- 2 GPUs: ~32 min
- 4 GPUs: ~17 min
- 8 GPUs: ~10 min

**Training (1 epoch, 13K features):**
- 1 GPU: ~90 min
- 2 GPUs: ~52 min
- 4 GPUs: ~32 min
- 8 GPUs: ~22 min

Add 50-100% buffer for cluster queuing and variation.

## Advanced Usage

### Custom Resource Specs

For one-off jobs with specific requirements:

```python
# In runner.py, modify the job_spec
job_spec = JobSpec(
    name="custom_harvest",
    command=[...],
    resources=ResourceSpec(
        gpus=4,
        cpus_per_task="16",  # More CPUs
        mem="128G",  # More RAM
        time="08:00:00",  # Longer time
    ),
)
```

### Array Jobs for Multi-Subject Training

Train SAEs for all subjects in parallel:

```python
# Create a custom submission function
def submit_multisubject():
    """Submit array job for all 8 subjects."""
    job_spec = JobSpec(
        name="mindeye2_multisubj",
        command=[
            "python",
            "harvest_prior_activations.py",
            "--config",
            "config_subj${SLURM_ARRAY_TASK_ID}.yaml",
        ],
        resources=ResourceSpec(
            gpus=1,
            cpus_per_task="8",
            mem="64G",
            time="04:00:00",
        ),
        array=8,  # One job per subject
        cwd=str(BASE_DIR),
    )
    return job_manager.submit(job_spec)
```

### Job Dependencies

Chain multiple jobs:

```python
# Harvest → Train → Evaluate
harvest_handle = submit_harvest(n_gpus=4)

train_spec = JobSpec(
    name="train_after_harvest",
    command=[...],
    depends_on=[harvest_handle.job_id],  # Wait for harvest
)
train_handle = job_manager.submit(train_spec)

eval_spec = JobSpec(
    name="eval_after_train",
    command=["python", "evaluate_sae.py"],
    depends_on=[train_handle.job_id],  # Wait for training
)
eval_handle = job_manager.submit(eval_spec)
```

### Priority and QoS

Some clusters support priority and Quality of Service:

```python
job_spec = JobSpec(
    name="high_priority_job",
    command=[...],
    resources=ResourceSpec(
        gpus=4,
        # ... other resources
    ),
    extra_sbatch_args=[
        "--qos=high",  # High priority queue
        "--priority=1000",  # Explicit priority
    ],
)
```

## Troubleshooting

### Job Won't Start

**Check queue:**
```bash
squeue -u $USER
```

**Check partition availability:**
```bash
sinfo -p <partition_name>
```

**Check account limits:**
```bash
sacctmgr show associations user=$USER format=Account%20,User%20,MaxJobs,MaxSubmit
```

### Job Failed

**Check logs:**
```bash
python runner.py logs --job-id 12345
```

**Common issues:**
1. **Out of Memory**: Reduce batch size in config.yaml
2. **Timeout**: Increase time limit in SLURM_CONFIG
3. **Module not found**: Check PYTHONPATH in job_spec env
4. **File not found**: Check cwd is correct

### Job Hangs

**Check GPU utilization:**
```bash
# SSH into compute node
ssh <node_name>
nvidia-smi
```

**Check process:**
```bash
ps aux | grep python
```

**Kill if needed:**
```bash
python runner.py cancel --job-id 12345
```

### Accelerate Issues

**Not configured:**
```bash
# On login node or in interactive session
accelerate config
```

**Wrong configuration:**
```bash
# Check config
cat ~/.cache/huggingface/accelerate/default_config.yaml

# Reconfigure
accelerate config
```

## Monitoring

### Real-Time Monitoring

**Watch queue:**
```bash
watch -n 10 'squeue -u $USER'
```

**Monitor GPU usage:**
```bash
# In another terminal, SSH to compute node
ssh <node_name>
watch -n 2 nvidia-smi
```

### Post-Job Analysis

**Job statistics:**
```bash
sacct -j 12345 --format=JobID,JobName,Partition,State,ExitCode,Elapsed,MaxRSS,MaxVMSize
```

**Efficiency report:**
```bash
seff 12345
```

## Best Practices

### 1. Test Locally First

Before submitting to cluster:
```bash
# Test on login node (if it has GPU) or request interactive session
srun --pty --gres=gpu:1 --mem=64G bash
python harvest_prior_activations.py --config config.yaml
```

### 2. Use Appropriate Resources

Don't over-request:
- ❌ Requesting 8 GPUs for single-GPU script
- ❌ Requesting 512GB RAM when you need 64GB
- ✅ Match resources to actual needs
- ✅ Monitor first job to tune requirements

### 3. Set Reasonable Time Limits

- Too short: Job killed before completion
- Too long: Lower priority in queue
- Sweet spot: 2x expected runtime

### 4. Use Job Arrays for Repetitive Tasks

Instead of submitting 8 individual jobs:
```bash
# Bad: 8 separate submissions
for i in {1..8}; do
    python runner.py harvest --config config_subj${i}.yaml
done

# Good: Single array job
python runner.py harvest-array --n-subjects 8
```

### 5. Clean Up Temporary Files

After successful completion:
```bash
rm -rf /tmp/slurm_jobs/mindeye2_sae/<job_id>
```

Or add to job script:
```python
job_spec = JobSpec(
    ...,
    cleanup=True,  # Auto-cleanup on success
)
```

## Example Workflow

Complete workflow for training SAE on 4 subjects:

```bash
# 1. Configure cluster settings
vim runner.py  # Edit SLURM_CONFIG

# 2. Test with one subject
python runner.py harvest --config config_subj01.yaml
python runner.py status --job-id <harvest_job_id>

# 3. If successful, submit full pipeline
python runner.py pipeline --harvest-gpus 4 --train-gpus 4

# 4. Monitor progress
python runner.py status --job-id <harvest_job_id>
python runner.py status --job-id <train_job_id>

# 5. Check results
python runner.py logs --job-id <train_job_id> | tail -n 50

# 6. If successful, scale to remaining subjects
for subj in 02 03 04 05 06 07 08; do
    sed "s/subj: 1/subj: $subj/" config.yaml > config_subj${subj}.yaml
    python runner.py pipeline --config config_subj${subj}.yaml --harvest-gpus 2 --train-gpus 2
    sleep 5  # Stagger submissions
done

# 7. Monitor all jobs
squeue -u $USER
```

## Support

For issues with:
- **MindEye2 SAE pipeline**: See main README
- **Slurm runner**: Check this guide
- **goodfire_core SlurmJobManager**: See goodfire-core documentation
- **Cluster-specific**: Contact your cluster administrators

## References

- [Slurm Documentation](https://slurm.schedmd.com/)
- [goodfire_core JobSpec API](https://github.com/goodfire-ai/goodfire-core)
- [Accelerate with Slurm](https://huggingface.co/docs/accelerate/usage_guides/slurm)
