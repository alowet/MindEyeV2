# MindEye2 SAE Training - Quick Start

Choose your setup:

## 🖥️ Slurm Cluster (Recommended)

**Configure once:**
```bash
# Edit cluster settings in runner.py (lines 26-45)
vim runner.py
```

**Run pipeline:**
```bash
# Submit both steps with automatic dependency
python runner.py pipeline --harvest-gpus 4 --train-gpus 4

# Monitor
python runner.py status --job-id <harvest_job_id>
python runner.py status --job-id <train_job_id>

# View logs
python runner.py logs --job-id <job_id>
```

See [`SLURM_GUIDE.md`](SLURM_GUIDE.md) for details.

---

## 💻 Local Machine / Interactive Node

**One command:**
```bash
bash run_full_pipeline.sh 4 config.yaml
```

**Or step by step:**
```bash
# 1. Extract activations (distributed)
bash run_harvest_distributed.sh 4 config.yaml

# 2. Train SAE (distributed)
bash run_train_sae_distributed.sh 4 config.yaml
```

---

## 📓 Jupyter Notebook

```bash
jupyter notebook mindeye2_sae_e2e.ipynb
```

Run cells sequentially for interactive workflow with visualizations.

---

## 📊 What You'll Get

After completion:
```
src/
├── prior_out_activations/    # ~30K tokens × 1664 dims
│   ├── shard_00000.pt         # With COCO image provenance
│   ├── shard_00001.pt
│   └── ...
├── sae_checkpoints/
│   ├── final_batch_topk_sae.pt  # 13,312 feature SAE
│   └── sae_analysis.png         # Feature statistics
└── config.yaml
```

---

## 🔧 Configuration

Before running, verify `config.yaml`:

```yaml
model:
  name: "final_subj01_pretrained_40sess_24bs"  # Your checkpoint
  subj: 1  # Subject number
  d_model: 1664  # CLIP embedding dimension

sae:
  d_in: 1664  # Must match model.d_model
  expansion_factor: 8  # 1664 × 8 = 13,312 features
  k: 64  # TopK sparsity

training:
  n_epochs: 1  # Single epoch
  batch_size: 8192  # Token-level
  learning_rate: 3e-4  # Adapted for fMRI data
```

---

## ⏱️ Expected Runtime

**With 4 GPUs:**
- Activation extraction: ~15 minutes
- SAE training: ~9 minutes
- **Total: ~24 minutes**

**With 1 GPU:**
- Activation extraction: ~52 minutes
- SAE training: ~24 minutes
- **Total: ~76 minutes**

---

## 🆘 Troubleshooting

**Out of memory during harvest:**
```yaml
activation_extraction:
  batch_size: 8  # Reduce from 16
```

**Out of memory during training:**
```yaml
training:
  batch_size: 4096  # Reduce from 8192
```

**Checkpoint not loading:**
```yaml
model:
  name: "your_actual_checkpoint_name"  # Check train_logs/ directory
```

**Can't find activations:**
```bash
ls prior_out_activations/  # Should see .pt files
```

---

## 📚 Full Documentation

- **[SAE_TRAINING_README.md](SAE_TRAINING_README.md)** - Comprehensive guide
- **[SLURM_GUIDE.md](SLURM_GUIDE.md)** - Slurm cluster usage
- **[DISTRIBUTED_TRAINING.md](DISTRIBUTED_TRAINING.md)** - Multi-GPU strategies

---

## 🎯 Next Steps After Training

**1. Analyze features:**
```python
from goodfire_core.saes import BatchTopKSAE

sae = BatchTopKSAE.from_checkpoint("sae_checkpoints/final_batch_topk_sae.pt")
features = sae.encode(activations)  # [tokens, 13312]
```

**2. Find max-activating examples:**
```python
# Feature 1234's top 10 images
feature_values = features[:, 1234]
top_images = image_indices[torch.topk(feature_values, k=10).indices]
```

**3. Feature steering:**
```python
features[:, 1234] *= 2.0  # Amplify feature
modified = sae.decode(features)  # Get modified activations
# Use modified activations for image reconstruction
```

---

## 📝 Citation

If you use this code:

```bibtex
@article{scotti2024mindeye2,
  title={MindEye2: Shared-Subject Models Enable fMRI-To-Image With 1 Hour of Data},
  author={Scotti, Paul and Bansal, Mihir and Goyal, Yash and others},
  journal={arXiv preprint arXiv:2403.11207},
  year={2024}
}
```
