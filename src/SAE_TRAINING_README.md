# MindEye2 Sparse Autoencoder Training

This directory contains tools for training Sparse Autoencoders (SAEs) on MindEye2's diffusion prior outputs.

## Overview

The SAE training pipeline extracts activations from the `prior_out` output of MindEye2's diffusion prior (CLIP embeddings with shape `[batch, 256, 1664]`) and trains a TopK SAE to learn interpretable features.

### Why SAEs for MindEye2?

- **Interpretability**: Decompose brain-derived CLIP embeddings into sparse, interpretable features
- **Feature Discovery**: Identify which semantic concepts are represented in fMRI-derived embeddings
- **Steering**: Enable targeted interventions on specific features during image reconstruction
- **Analysis**: Compare feature representations across subjects or brain regions

## Architecture

```
fMRI Voxels → Ridge → Backbone → Diffusion Prior → prior_out [batch, 256, 1664]
                                                         ↓
                                               Token-level: [batch*256, 1664]
                                                         ↓
                                               BatchTopK SAE (13,312 features)
```

## Key Differences from Text SAE Training

| Aspect | Text SAEs | MindEye2 SAEs |
|--------|-----------|---------------|
| **Data Source** | Internet text (millions of tokens) | fMRI voxels (~30K tokens) |
| **Model** | Language model hidden states | Diffusion prior CLIP embeddings |
| **Activation Shape** | `[seq_len, d_model]` | `[256, 1664]` per sample |
| **Provenance** | Text tokens | COCO image indices |
| **Batch Size** | 32K+ tokens | 8K tokens (smaller dataset) |
| **Learning Rate** | 5e-5 | 3e-4 (higher for single epoch) |

## Files

### Core Scripts
- **`harvest_prior_activations.py`**: Extract activations from trained MindEye2 model
- **`train_sae.py`**: Train BatchTopK SAE on extracted activations
- **`mindeye2_sae_e2e.ipynb`**: End-to-end interactive workflow notebook

### Configuration
- **`config.yaml`**: Central configuration for model, SAE, and training parameters

### Helper Scripts
- **`runner.py`**: Slurm cluster job submission and management (recommended)
- **`run_harvest_distributed.sh`**: Multi-GPU activation extraction (local)
- **`run_train_sae_distributed.sh`**: Multi-GPU SAE training (local)
- **`run_full_pipeline.sh`**: Complete end-to-end pipeline (local)

### Documentation
- **`SAE_TRAINING_README.md`**: This file - comprehensive SAE training guide
- **`SLURM_GUIDE.md`**: Detailed guide for using the Slurm runner
- **`DISTRIBUTED_TRAINING.md`**: Multi-GPU training strategies and benchmarks

## Quick Start

### Option 1: Slurm Cluster (Recommended for Production)

Submit jobs to a Slurm cluster using the runner:

```bash
# Full pipeline with automatic job dependencies
python runner.py pipeline --harvest-gpus 4 --train-gpus 4

# Or step by step
python runner.py harvest --distributed 4  # Submit harvest job
python runner.py train --gpus 4           # Submit training job
```

See [`SLURM_GUIDE.md`](SLURM_GUIDE.md) for detailed Slurm usage.

### Option 2: Interactive / Local Machine

Run the full pipeline with distributed activation extraction:

```bash
# Use 4 GPUs for activation extraction, then train SAE
bash run_full_pipeline.sh 4 config.yaml
```

### Option 2: Step by Step

1. **Extract activations** (distributed across 4 GPUs):
```bash
bash run_harvest_distributed.sh 4 config.yaml
# OR single GPU:
python harvest_prior_activations.py --config config.yaml
```

2. **Train SAE**:
```bash
# Single GPU
python train_sae.py --config config.yaml

# OR Multi-GPU distributed training (faster!)
bash run_train_sae_distributed.sh 4 config.yaml
# OR
accelerate launch --num_processes=4 train_sae.py --config config.yaml
```

### Option 3: Interactive Notebook

Open and run `mindeye2_sae_e2e.ipynb` for step-by-step execution with visualizations.

## Configuration Guide

Edit `config.yaml` to customize your SAE training:

### Model Configuration

```yaml
model:
  name: "final_subj01_pretrained_40sess_24bs"  # Your trained model checkpoint
  subj: 1  # Subject number (1-8)
  hidden_dim: 4096  # MindEye2 hidden dimension
  n_blocks: 4  # Number of backbone blocks
  clip_seq_dim: 256  # CLIP sequence length
  clip_emb_dim: 1664  # CLIP embedding dimension
  d_model: 1664  # SAE input dimension (= clip_emb_dim)
```

### SAE Architecture

```yaml
sae:
  d_in: 1664  # CLIP embedding dimension
  expansion_factor: 8  # 1664 * 8 = 13,312 features
  k: 64  # TopK sparsity (features per token)
  aux_k: 256  # Auxiliary features for dead neuron revival
  dead_feature_threshold: 100000  # Steps before feature considered dead
```

**Hyperparameter Guidelines:**
- **expansion_factor**: Typically 8-32x. Higher = more features, slower training
- **k**: Controls sparsity. Start with 32-64 for CLIP embeddings
- **aux_k**: Should be k * (2-8). Higher helps reduce dead features

### Training Configuration

```yaml
training:
  n_epochs: 1  # Single epoch recommended for small datasets
  batch_size: 8192  # Token-level batch size
  learning_rate: 3e-4  # Higher than text SAEs due to single epoch
  aux_loss_weight: 0.3  # Weight for dead feature revival loss
```

### Activation Extraction

```yaml
activation_extraction:
  activations_dataset: "prior_out_activations"  # Output directory name
  batch_size: 16  # Forward pass batch size
  n_shards: 20  # Parallel storage shards
  buffer_size: 128  # Activations per shard buffer
  store_provenance: true  # Store COCO image indices
  use_distributed: true  # Enable multi-GPU extraction
```

## Output Files

After running the pipeline, you'll have:

```
src/
├── prior_out_activations/  # Extracted activations
│   ├── shard_00000.pt
│   ├── shard_00001.pt
│   └── ...
├── sae_checkpoints/
│   ├── final_batch_topk_sae.pt  # Trained SAE model
│   └── sae_analysis.png  # Feature statistics plots
└── logs/  # W&B logs (if enabled)
```

## Using Trained SAEs

### Load SAE

```python
from goodfire_core.saes import BatchTopKSAE

sae = BatchTopKSAE.from_checkpoint("sae_checkpoints/final_batch_topk_sae.pt")
sae = sae.to("cuda")
sae.eval()
```

### Encode Activations to Features

```python
# Get prior_out from MindEye2: [batch, 256, 1664]
prior_out = model.diffusion_prior.p_sample_loop(...)

# Flatten to token-level: [batch * 256, 1664]
activations = prior_out.flatten(0, 1)

# Encode to sparse features
with torch.no_grad():
    features = sae.encode(activations)  # [batch * 256, 13312]
    # features has exactly k=64 non-zero elements per row
```

### Find Max-Activating Examples

```python
from goodfire_core.storage import FilesystemStorage
from goodfire_core.storage.sharding.partition_reader import TokenActivationsFromPartitionedStorage

# Load activations with provenance
storage = FilesystemStorage(".")
reader = TokenActivationsFromPartitionedStorage(
    storage=storage,
    dataset_name="prior_out_activations",
    batch_size=1000,
)

# Collect features and image indices
feature_activations = []
image_indices = []

for batch in reader:
    acts = batch.acts.to("cuda")
    if acts.dim() == 3:
        acts = acts.flatten(0, 1)

    features = sae.encode(acts)
    feature_activations.append(features.cpu())
    image_indices.append(batch.sequence_ids)  # COCO indices

feature_activations = torch.cat(feature_activations, dim=0)
image_indices = np.concatenate(image_indices)

# Find max-activating images for feature 1234
feature_idx = 1234
feature_values = feature_activations[:, feature_idx]
top_k = 10
top_indices = torch.topk(feature_values, k=top_k).indices
top_images = image_indices[top_indices]

print(f"Top {top_k} images for feature {feature_idx}: {top_images}")
```

### Feature Steering

```python
# Intervene on SAE features during reconstruction
with torch.no_grad():
    # Original reconstruction
    prior_out = model.diffusion_prior.p_sample_loop(...)
    activations = prior_out.flatten(0, 1)

    # Encode, modify, decode
    features = sae.encode(activations)

    # Amplify feature 1234
    features[:, 1234] *= 2.0

    # Decode back to CLIP embeddings
    modified_activations = sae.decode(features)

    # Reshape and use for image generation
    modified_prior_out = modified_activations.reshape(-1, 256, 1664)

    # Generate image with modified features
    samples = utils.unclip_recon(
        modified_prior_out,
        diffusion_engine,
        vector_suffix,
        num_samples=1
    )
```

## Important Notes

### Checkpoint Loading

The activation harvesting script creates a model structure that **must match** your saved checkpoint:
- If your checkpoint was trained with `blurry_recon=True` (default), the script sets `blurry_recon=True` when loading
- The blurry reconstruction layers are loaded but not used during activation extraction
- This ensures `strict=True` checkpoint loading works correctly

If you encounter checkpoint loading errors, verify:
1. Model name matches your checkpoint: `config.yaml` → `model.name`
2. Checkpoint exists at: `./train_logs/{model_name}/last.pth`
3. Architecture parameters match (hidden_dim, n_blocks, etc.)

## Troubleshooting

### Out of Memory (OOM)

**During Activation Extraction:**
- Reduce `activation_extraction.batch_size` in config.yaml
- Use more GPUs: `bash run_harvest_distributed.sh 8`
- Reduce `buffer_size` to write to disk more frequently

**During SAE Training:**
- Reduce `training.batch_size` (try 4096 or 2048)
- Use gradient accumulation (not yet implemented)
- Reduce `sae.expansion_factor` (try 4x instead of 8x)

### Dead Features

If you see >50% dead features after training:
- Increase `training.aux_loss_weight` (try 0.5-1.0)
- Increase `sae.aux_k` (try 512-1024)
- Train for more epochs (try 2-3)
- Reduce `sae.k` (try 32-48)

### Poor Reconstruction

If cosine similarity < 0.90:
- Increase training epochs
- Increase batch size
- Reduce sparsity (`k`) or expansion factor
- Check for gradient clipping issues

### Activation Extraction Hangs

- Check GPU memory usage: `nvidia-smi`
- Verify model checkpoint exists at `./train_logs/{model_name}/last.pth`
- Check data paths in config.yaml
- Try single GPU first: `python harvest_prior_activations.py --config config.yaml`

## Performance Tips

### Speed Up Activation Extraction
- Use multiple GPUs: `bash run_harvest_distributed.sh 8`
- Increase `activation_extraction.batch_size` (if memory allows)
- Reduce `timesteps` in p_sample_loop (line 296 of harvest_prior_activations.py)

### Speed Up SAE Training
- **Use multiple GPUs**: `bash run_train_sae_distributed.sh 8` (most effective!)
- Increase `training.batch_size` (if memory allows)
- Reduce `training.log_every` and `eval_every`
- Disable W&B logging: set `training.experiment_tracking.enabled: false`

### Distributed Training Notes

**SAE Training with Multiple GPUs:**
- Uses Accelerate's DDP (DistributedDataParallel)
- Each GPU processes full batches independently
- Gradients are synchronized across GPUs
- Effective batch size = `batch_size * num_gpus` (not split)
- Training speedup: ~linear with number of GPUs

**Important:** If `goodfire_core.saes.trainer.train_sae` doesn't natively support accelerator-wrapped models, the script automatically falls back to single-process training on the main GPU. This is handled transparently with appropriate warnings.

## Advanced Usage

### Multi-Subject SAEs

Train SAEs for multiple subjects and compare features:

```bash
for subj in 1 2 3 4 5 6 7 8; do
    # Update config
    sed -i "s/subj: .*/subj: $subj/" config.yaml
    sed -i "s/experiment_name: .*/experiment_name: \"mindeye2_sae_subj${subj}\"/" config.yaml

    # Run pipeline
    bash run_full_pipeline.sh 4 config.yaml

    # Rename outputs
    mv sae_checkpoints sae_checkpoints_subj${subj}
    mv prior_out_activations prior_out_activations_subj${subj}
done
```

### Custom Activation Hooks

To extract activations from different layers, modify `harvest_prior_activations.py`:

```python
# Instead of using p_sample_loop output, hook intermediate layers
def hook_fn(module, input, output):
    return output  # Capture this

# Register hook
handle = model.diffusion_prior.net.layers[5].register_forward_hook(hook_fn)

# Run forward pass
output = model.diffusion_prior(...)

# Remove hook
handle.remove()
```

## Citation

If you use this code, please cite:

```bibtex
@article{scotti2023mindeye2,
  title={MindEye2: Shared-Subject Models Enable fMRI-To-Image With 1 Hour of Data},
  author={Scotti, Paul and Bansal, Mihir and Goyal, Yash and others},
  journal={arXiv preprint arXiv:2403.11207},
  year={2024}
}

@article{cunningham2023sparse,
  title={Sparse Autoencoders Find Highly Interpretable Features in Language Models},
  author={Cunningham, Hoagy and Ewart, Aidan and others},
  journal={arXiv preprint arXiv:2309.08600},
  year={2023}
}
```

## References

- [MindEye2 Paper](https://arxiv.org/abs/2403.11207)
- [Goodfire SAE Library](https://github.com/goodfire-ai/goodfire-core)
- [SAE Tutorial](https://arena3-chapter1-transformer-interp.streamlit.app/)
- [Anthropic SAE Research](https://transformer-circuits.pub/2023/monosemantic-features)

## Support

For issues specific to:
- **MindEye2 model**: See main repository README
- **SAE training**: Open issue with `[SAE]` prefix
- **Goodfire Core**: https://github.com/goodfire-ai/goodfire-core/issues
