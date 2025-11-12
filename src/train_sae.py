"""
Train Sparse Autoencoder on MindEye2 prior_out activations.

This script:
1. Loads harvested prior_out activations from TokenShardWriter storage
2. Trains a BatchTopK SAE following llama_sae_e2e.ipynb pattern
3. Supports distributed training with accelerate for multi-GPU
4. Supports W&B logging and checkpointing
5. Evaluates reconstruction quality and feature statistics

Usage:
    # Single GPU
    python train_sae.py --config config.yaml

    # Multi-GPU with accelerate
    accelerate launch --num_processes=4 train_sae.py --config config.yaml

The script expects activations to be already harvested via harvest_prior_activations.py
"""

import argparse
import yaml
from pathlib import Path
import gc

import torch
from accelerate import Accelerator

# Goodfire Core imports
from goodfire_core.storage import FilesystemStorage
from goodfire_core.storage.sharding.partition_reader import TokenActivationsFromPartitionedStorage
from goodfire_core.saes import BatchTopKSAE
from goodfire_core.saes.trainer import train_sae
from goodfire_core.saes.callbacks import SAEWandBCallback


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_sae(config, device):
    """Create BatchTopK SAE with configuration parameters."""
    sae_config = config['sae']

    d_sae = sae_config['d_in'] * sae_config['expansion_factor']

    print(f"\n🧠 Creating BatchTopKSAE...")
    print(f"   Input dimension (d_model): {sae_config['d_in']}")
    print(f"   Feature dimension (d_sae): {d_sae:,}")
    print(f"   TopK sparsity (k): {sae_config['k']}")
    print(f"   Auxiliary k (aux_k): {sae_config['aux_k']}")
    print(f"   Dead feature threshold: {sae_config['dead_feature_threshold']:,}")
    print(f"   Normalization constant: {sae_config['normalization_constant']}")

    sae = BatchTopKSAE(
        d_model=sae_config['d_in'],
        d_sae=d_sae,
        k=sae_config['k'],
        aux_k=sae_config['aux_k'],
        dead_feature_threshold=sae_config['dead_feature_threshold'],
        normalization_constant=sae_config['normalization_constant'],
    ).to(device)

    num_params = sum(p.numel() for p in sae.parameters())
    print(f"   Total parameters: {num_params:,}")

    # Check GPU memory
    if torch.cuda.is_available():
        memory_with_sae = torch.cuda.memory_allocated() / (1024**3)  # GB
        print(f"🖥️  GPU Memory with SAE: {memory_with_sae:.1f}GB")

    return sae


def setup_data_source(config):
    """Setup data source for SAE training."""
    base_dir = Path(config['base_dir'])
    storage = FilesystemStorage(base_dir)

    activations_dataset = config['activation_extraction']['activations_dataset']

    print(f"\n📂 Setting up data source...")
    print(f"   Dataset: {activations_dataset}")
    print(f"   Location: {base_dir / activations_dataset}")

    train_source = TokenActivationsFromPartitionedStorage(
        storage=storage,
        dataset_name=activations_dataset,
        batch_size=config['training']['batch_size'],
    )

    print(f"   Batch size: {config['training']['batch_size']}")
    print(f"✅ Data source ready")

    return train_source


def setup_callbacks(config, accelerator):
    """Setup training callbacks (W&B, checkpointing, etc.)."""
    callbacks = []

    # Checkpointing directory
    checkpoint_dir = Path(config['base_dir']) / config['checkpoints_dir']
    checkpoint_dir.mkdir(exist_ok=True, parents=True)
    print(f"\n💾 Checkpoints will be saved to: {checkpoint_dir}")

    # W&B logging (only on main process)
    tracking_config = config['training']['experiment_tracking']
    if tracking_config['enabled'] and tracking_config['backend'] == 'wandb' and accelerator.is_main_process:
        # Create descriptive run name
        subj = config['model']['subj']
        sae_config = config['sae']

        run_name = (
            f"topk-sae-mindeye2-subj{subj:02d}-"
            f"k{sae_config['k']}-{sae_config['expansion_factor']}x"
        )

        callbacks.append(
            SAEWandBCallback(
                project=tracking_config['project'],
                name=run_name,
                group="mindeye2-sae-experiments",
                job_type="sae-training",
                log_every=config['training']['log_every'],
                eval_every=config['training']['eval_every'],
                config=config,  # Log full config to W&B
            )
        )
        print(f"📊 W&B logging enabled:")
        print(f"   Project: {tracking_config['project']}")
        print(f"   Run name: {run_name}")

    return callbacks, checkpoint_dir


def evaluate_sae(sae, train_source, config, device):
    """Evaluate trained SAE performance."""
    print("\n" + "=" * 80)
    print("SAE Evaluation")
    print("=" * 80)

    sae.eval()

    # Get evaluation batch
    train_source.reset()
    eval_batch = next(iter(train_source))
    eval_acts = eval_batch.acts[:1000].to(device)  # Sample 1000 tokens

    # Flatten if needed
    if eval_acts.dim() == 3:
        eval_acts = eval_acts.flatten(0, 1)

    print(f"Evaluation batch shape: {eval_acts.shape}")

    with torch.no_grad():
        # Compute loss
        loss_obj = sae.compute_loss(
            eval_acts,
            aux_loss_weight=config['training']['aux_loss_weight']
        )

        # Get reconstruction and features
        reconstruction, features = sae.forward(eval_acts)

    print("\n📈 Loss Metrics:")
    print("=" * 50)
    print(f"Reconstruction Loss: {loss_obj.reconstruction_loss.item():.6f}")
    print(f"Auxiliary Loss: {loss_obj.sparsity_loss.item():.6f}")
    print(f"Total Loss: {loss_obj.loss.item():.6f}")

    # Dead feature analysis
    if hasattr(sae, 'last_activated_at'):
        dead_features = (sae.last_activated_at > sae.dead_feature_threshold).sum().item()
        dead_pct = dead_features / sae.d_sae * 100
        print(f"\n💀 Dead Features: {dead_features:,} / {sae.d_sae:,} ({dead_pct:.1f}%)")

    # Sparsity analysis
    active_features = (features != 0).sum(dim=1).float().mean().item()
    expected_k = config['sae']['k']
    print(f"\n🎯 Sparsity:")
    print(f"   Mean active features: {active_features:.1f}")
    print(f"   Expected (k): {expected_k}")
    print(f"   Actual vs Expected: {active_features / expected_k:.1%}")

    # Reconstruction quality
    mse = torch.nn.functional.mse_loss(reconstruction, eval_acts).item()
    cosine_sim = torch.nn.functional.cosine_similarity(
        reconstruction, eval_acts, dim=-1
    ).mean().item()

    print(f"\n🎨 Reconstruction Quality:")
    print(f"   MSE: {mse:.6f}")
    print(f"   Cosine Similarity: {cosine_sim:.4f}")

    return {
        'reconstruction_loss': loss_obj.reconstruction_loss.item(),
        'aux_loss': loss_obj.sparsity_loss.item(),
        'total_loss': loss_obj.loss.item(),
        'dead_features': dead_features if hasattr(sae, 'last_activated_at') else 0,
        'mean_active_features': active_features,
        'mse': mse,
        'cosine_sim': cosine_sim,
    }


def train_sae_pipeline(config_path):
    """Main pipeline for SAE training with distributed support."""

    # Load configuration
    config = load_config(config_path)

    # Initialize accelerator for distributed training
    accelerator = Accelerator(
        split_batches=False,
        mixed_precision="fp16",
        gradient_accumulation_steps=config['training'].get('gradient_accumulation_steps', 1)
    )

    device = accelerator.device
    is_main_process = accelerator.is_main_process

    if is_main_process:
        print("=" * 80)
        print("MindEye2 SAE Training Pipeline")
        print("=" * 80)
        print(f"Experiment: {config['experiment_name']}")
        print(f"Description: {config['description']}")
        print(f"Model: {config['model']['name']}")
        print(f"Subject: {config['model']['subj']}")
        print(f"SAE Input Dim: {config['sae']['d_in']}")
        print(f"SAE Features: {config['sae']['d_in'] * config['sae']['expansion_factor']:,}")
        print(f"Training Epochs: {config['training']['n_epochs']}")
        print(f"\n🚀 Distributed Training:")
        print(f"   Device: {device}")
        print(f"   World size: {accelerator.state.num_processes}")
        print(f"   Process index: {accelerator.process_index}")
        print(f"   Mixed precision: {accelerator.state.mixed_precision}")

    # Clear GPU memory
    torch.cuda.empty_cache()
    gc.collect()

    # Setup data source
    train_source = setup_data_source(config)

    # Create SAE
    sae = setup_sae(config, device)

    # Prepare SAE with accelerator (handles DDP wrapping)
    sae = accelerator.prepare(sae)

    # Setup callbacks
    callbacks, checkpoint_dir = setup_callbacks(config, accelerator)

    # Train SAE
    if is_main_process:
        print("\n" + "=" * 80)
        print("Starting SAE Training")
        print("=" * 80)

    # Note: The goodfire_core train_sae function may not natively support accelerator
    # If it doesn't work, we'll need to implement a custom training loop
    # For now, we'll try passing the prepared model
    try:
        _history = train_sae(  # Training history (unused but returned by trainer)
            sae=sae,
            train_source=train_source,
            n_epochs=config['training']['n_epochs'],
            batch_size=config['training']['batch_size'],
            lr=config['training']['learning_rate'],
            device=device,
            callbacks=callbacks,
            use_lr_scheduler=config['training']['use_lr_scheduler'],
            lr_warmup_fraction=config['training']['lr_warmup_fraction'],
            lr_cooldown_fraction=config['training']['lr_cooldown_fraction'],
            clip_grad_max_norm=config['training']['clip_grad_max_norm'],
            aux_loss_weight=config['training']['aux_loss_weight'],
            aux_warmup_fraction=config['training']['aux_warmup_fraction'],
            autocast_dtype=torch.float16,
            log_every=config['training']['log_every'],
        )
    except Exception as e:
        if is_main_process:
            print(f"\n⚠️  Warning: Standard training failed with accelerator-wrapped model: {e}")
            print("Falling back to single-process training mode...")

        # Fallback: unwrap and train on main process only
        if is_main_process:
            unwrapped_sae = accelerator.unwrap_model(sae)
            _history = train_sae(  # Training history (unused but returned by trainer)
                sae=unwrapped_sae,
                train_source=train_source,
                n_epochs=config['training']['n_epochs'],
                batch_size=config['training']['batch_size'],
                lr=config['training']['learning_rate'],
                device=device,
                callbacks=callbacks,
                use_lr_scheduler=config['training']['use_lr_scheduler'],
                lr_warmup_fraction=config['training']['lr_warmup_fraction'],
                lr_cooldown_fraction=config['training']['lr_cooldown_fraction'],
                clip_grad_max_norm=config['training']['clip_grad_max_norm'],
                aux_loss_weight=config['training']['aux_loss_weight'],
                aux_warmup_fraction=config['training']['aux_warmup_fraction'],
                autocast_dtype=torch.float16,
                log_every=config['training']['log_every'],
            )
            sae = unwrapped_sae
        else:
            # Non-main processes wait
            accelerator.wait_for_everyone()
            return None, None, None

    # Wait for all processes to finish training
    accelerator.wait_for_everyone()

    # Save final model (only on main process)
    if is_main_process:
        final_model_path = checkpoint_dir / "final_batch_topk_sae.pt"
        unwrapped_sae = accelerator.unwrap_model(sae)
        unwrapped_sae.save_checkpoint(str(final_model_path))
        print(f"\n💾 Final model saved to: {final_model_path}")

        # Evaluate SAE
        eval_results = evaluate_sae(unwrapped_sae, train_source, config, device)

        print("\n" + "=" * 80)
        print("🎉 SAE Training Complete!")
        print("=" * 80)
        print(f"Final model: {final_model_path}")
        print(f"Checkpoints: {checkpoint_dir}")
        print("=" * 80)

        return unwrapped_sae, eval_results, str(final_model_path)
    else:
        return None, None, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SAE on MindEye2 activations")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration YAML file"
    )
    args = parser.parse_args()

    train_sae_pipeline(args.config)
