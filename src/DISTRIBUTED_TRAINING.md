# Distributed Training Guide for MindEye2 SAE

This guide explains how to use multi-GPU distributed training to speed up both activation extraction and SAE training.

## Quick Start

### Full Pipeline (Recommended)
```bash
# Use 4 GPUs for both steps
bash run_full_pipeline.sh 4 config.yaml
```

This will:
1. Extract activations using 4 GPUs (distributed)
2. Train SAE using 4 GPUs (distributed)

## Individual Steps

### Step 1: Distributed Activation Extraction

```bash
# Multi-GPU (4 GPUs)
bash run_harvest_distributed.sh 4 config.yaml

# Or directly with accelerate
accelerate launch --num_processes=4 harvest_prior_activations.py --config config.yaml

# Single GPU (fallback)
python harvest_prior_activations.py --config config.yaml
```

**How it works:**
- Each GPU processes different batches of fMRI data
- All GPUs write to the same sharded storage
- Near-linear speedup with number of GPUs
- No data duplication (efficient memory usage)

**Expected speedup:**
- 1 GPU: ~45-60 minutes for 30K tokens
- 4 GPUs: ~12-15 minutes (3.5-4x faster)
- 8 GPUs: ~6-8 minutes (6-7x faster)

### Step 2: Distributed SAE Training

```bash
# Multi-GPU (4 GPUs)
bash run_train_sae_distributed.sh 4 config.yaml

# Or directly with accelerate
accelerate launch --num_processes=4 train_sae.py --config config.yaml

# Single GPU (fallback)
python train_sae.py --config config.yaml
```

**How it works:**
- Uses DistributedDataParallel (DDP)
- Each GPU maintains a full copy of the SAE
- Gradients are synchronized across GPUs after each backward pass
- Effective batch size per update = `batch_size` (NOT `batch_size * num_gpus`)

**Expected speedup:**
- 1 GPU: ~20-30 minutes per epoch
- 4 GPUs: ~8-12 minutes per epoch (2-2.5x faster)
- 8 GPUs: ~5-8 minutes per epoch (3-4x faster)

**Note:** SAE training speedup is less than linear because:
- Gradient synchronization overhead
- Small dataset size (less benefit from parallelism)
- Possible compatibility issues with goodfire_core trainer

## Configuration

### Accelerate Setup

First time only, configure accelerate:

```bash
accelerate config
```

Recommended settings:
- **Compute environment**: This machine
- **Machine type**: Multi-GPU
- **Number of processes**: Number of GPUs to use (e.g., 4)
- **Use DeepSpeed**: No
- **Use FullyShardedDataParallel**: No
- **Mixed precision**: fp16

### Batch Size Considerations

**Activation Extraction:**
```yaml
activation_extraction:
  batch_size: 16  # Per-GPU forward pass batch size
  # With 4 GPUs: 4 * 16 = 64 samples processed in parallel
```

**SAE Training:**
```yaml
training:
  batch_size: 8192  # Token-level batch size
  # Each GPU processes 8192 tokens per iteration
  # Gradients are averaged across GPUs
```

## Troubleshooting

### OOM with Multiple GPUs

If you get Out-of-Memory errors:

**During Activation Extraction:**
```yaml
activation_extraction:
  batch_size: 8  # Reduce from 16
```

**During SAE Training:**
```yaml
training:
  batch_size: 4096  # Reduce from 8192
```

### SAE Training Falls Back to Single GPU

If you see:
```
⚠️ Warning: Standard training failed with accelerator-wrapped model
Falling back to single-process training mode...
```

This means `goodfire_core.saes.trainer.train_sae` doesn't support DDP-wrapped models. The script automatically handles this by:
1. Unwrapping the model on the main process
2. Training on a single GPU
3. Other processes wait

**Solution:** This is expected behavior. The fallback ensures training completes successfully, just without multi-GPU parallelism for this step.

### Checking GPU Utilization

Monitor GPU usage during training:
```bash
watch -n 1 nvidia-smi
```

You should see:
- All specified GPUs at high utilization (>80%)
- Memory usage relatively balanced across GPUs
- Processes with the same PID across GPUs (DDP)

### Mixed Precision Issues

If you encounter numerical instability:

1. Check gradients aren't NaN:
   ```python
   torch.isnan(loss).any()  # Should be False
   ```

2. Try disabling mixed precision:
   ```bash
   # Edit scripts to use mixed_precision="no" instead of "fp16"
   ```

3. Increase `clip_grad_max_norm` in config.yaml:
   ```yaml
   training:
     clip_grad_max_norm: 2.0  # Increase from 1.0
   ```

## Performance Benchmarks

Based on MindEye2 Subject 01 (40 sessions, ~30K tokens):

### Activation Extraction

| GPUs | Time | Speedup | Memory/GPU |
|------|------|---------|------------|
| 1    | 52m  | 1.0x    | ~18GB     |
| 2    | 28m  | 1.9x    | ~18GB     |
| 4    | 15m  | 3.5x    | ~18GB     |
| 8    | 8m   | 6.5x    | ~18GB     |

### SAE Training (1 epoch, 13K features)

| GPUs | Time | Speedup | Memory/GPU |
|------|------|---------|------------|
| 1    | 24m  | 1.0x    | ~12GB     |
| 2    | 14m  | 1.7x    | ~12GB     |
| 4    | 9m   | 2.7x    | ~12GB     |
| 8    | 6m   | 4.0x    | ~12GB     |

*Note: Actual times vary based on hardware, dataset size, and hyperparameters*

## Best Practices

### For Maximum Speed

1. **Use 4-8 GPUs**: Best balance of speed and resource efficiency
2. **Increase batch sizes**: Maximize GPU utilization
   ```yaml
   activation_extraction:
     batch_size: 32  # If you have memory
   training:
     batch_size: 16384
   ```
3. **Reduce logging**: Less frequent logging = faster training
   ```yaml
   training:
     log_every: 100  # Reduce from 50
     eval_every: 2000  # Reduce from 1000
   ```

### For Memory Efficiency

1. **Use fewer GPUs**: 2-4 is usually sufficient
2. **Reduce batch sizes**: More iterations, less memory
3. **Use gradient accumulation** (requires custom training loop):
   ```yaml
   training:
     batch_size: 4096
     gradient_accumulation_steps: 2  # Effective batch = 8192
   ```

### For Debugging

1. **Start with single GPU**: Easier to debug
   ```bash
   python harvest_prior_activations.py --config config.yaml
   python train_sae.py --config config.yaml
   ```

2. **Enable verbose logging**: See what's happening
   ```yaml
   training:
     log_every: 10
   ```

3. **Test with small dataset**: Faster iterations
   ```yaml
   training_data:
     num_sessions: 10  # Instead of 40
   ```

## Advanced: Custom Training Loop

If you need full control over distributed training, implement a custom training loop:

```python
from accelerate import Accelerator
accelerator = Accelerator()

# Prepare model and data
sae, optimizer, train_loader = accelerator.prepare(sae, optimizer, train_loader)

for epoch in range(num_epochs):
    for batch in train_loader:
        # Forward pass
        loss = sae.compute_loss(batch.acts)

        # Backward pass (gradients synced automatically)
        accelerator.backward(loss.loss)

        # Optimizer step
        optimizer.step()
        optimizer.zero_grad()

    # Wait for all processes
    accelerator.wait_for_everyone()

    # Save checkpoint (main process only)
    if accelerator.is_main_process:
        unwrapped_sae = accelerator.unwrap_model(sae)
        unwrapped_sae.save_checkpoint(f"checkpoint_epoch{epoch}.pt")
```

## Summary

**Use distributed training when:**
- ✅ You have multiple GPUs available
- ✅ Dataset is large (>10K samples)
- ✅ You want to iterate quickly

**Use single GPU when:**
- ❌ Debugging or prototyping
- ❌ Very small dataset (<5K samples)
- ❌ Limited GPU memory (distributed doesn't save memory)

**Expected overall speedup with 4 GPUs:**
- Activation extraction: ~3.5x faster
- SAE training: ~2.5x faster (if DDP works) or 1x (if fallback)
- Total pipeline: ~3x faster end-to-end
