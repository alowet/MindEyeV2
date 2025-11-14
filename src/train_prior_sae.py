"""
Train Sparse Autoencoder on MindEye2 prior_out activations.

This script:
1. Loads harvested prior_out activations from TokenShardWriter storage
2. Trains a BatchTopK SAE following llama_sae_e2e.ipynb pattern
3. Supports distributed training with DDP for multi-GPU
4. Supports W&B logging and checkpointing
5. Evaluates reconstruction quality and feature statistics

Usage:
    # Single GPU
    python train_sae.py --config config.yaml

    # Multi-GPU with DDP (automatically detected by torchrun)
    torchrun --nnodes=1 --nproc_per_node=4 train_sae.py --config config.yaml

The script expects activations to be already harvested via harvest_prior_activations.py
"""

import argparse
import yaml
from pathlib import Path
import gc
import os
import json

import torch
import torch.distributed as dist

# Goodfire Core imports
from goodfire_core.storage import FilesystemStorage
from goodfire_core.storage.sharding.partition_reader import TokenActivationsFromPartitionedStorage
from goodfire_core.saes import BatchTopKSAE
from goodfire_core.saes.trainer import train_sae, evaluate_sae
from goodfire_core.saes.callbacks import SAEWandBCallback
from goodfire_core.training.utils import unwrap_ddp


def load_config(config_path):
    """Load configuration from YAML file."""
    print(f"Loading config from: {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def is_ddp() -> bool:
    """Check if running in DDP environment."""
    return int(os.environ.get("WORLD_SIZE", 1)) > 1


def setup_ddp():
    """Initialize DDP if WORLD_SIZE > 1."""
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        print(f"[Rank {rank}/{world_size}] DDP initialized on GPU {local_rank}")

    return rank, local_rank, world_size


def cleanup_ddp(world_size: int):
    """Clean up DDP if it was initialized."""
    if world_size > 1:
        dist.destroy_process_group()


def setup_sae(config, device, checkpoint_path=None):
    """Create BatchTopK SAE with configuration parameters.
    
    Args:
        config: Configuration dictionary
        device: Device to load model on
        checkpoint_path: Optional path to checkpoint to load from
    """
    sae_config = config['sae']

    d_sae = sae_config['d_in'] * sae_config['expansion_factor']

    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"\n🔄 Loading SAE from checkpoint: {checkpoint_path}")
        sae = BatchTopKSAE.from_checkpoint(str(checkpoint_path))
        sae = sae.to(device)
        print(f"✅ Checkpoint loaded successfully")
    else:
        print(f"\n🧠 Creating BatchTopKSAE...")
        sae = BatchTopKSAE(
            d_model=sae_config['d_in'],
            d_sae=d_sae,
            k=sae_config['k'],
            aux_k=sae_config['aux_k'],
            dead_feature_threshold=sae_config['dead_feature_threshold'],
            normalization_constant=sae_config['normalization_constant'],
        ).to(device)

    print(f"   Input dimension (d_model): {sae_config['d_in']}")
    print(f"   Feature dimension (d_sae): {d_sae:,}")
    print(f"   TopK sparsity (k): {sae_config['k']}")
    print(f"   Auxiliary k (aux_k): {sae_config['aux_k']}")
    print(f"   Dead feature threshold: {sae_config['dead_feature_threshold']:,}")
    print(f"   Normalization constant: {sae_config['normalization_constant']}")

    num_params = sum(p.numel() for p in sae.parameters())
    print(f"   Total parameters: {num_params:,}")

    # Check GPU memory
    if torch.cuda.is_available():
        memory_with_sae = torch.cuda.memory_allocated() / (1024**3)  # GB
        print(f"🖥️  GPU Memory with SAE: {memory_with_sae:.1f}GB")

    return sae


def setup_data_source(config, batch_size, rank=0):
    """Setup data source for SAE training."""
    base_dir = Path(config['base_dir'])
    storage = FilesystemStorage(base_dir)

    activations_dataset = config['activation_extraction']['activations_dataset']

    print(f"\n📂 Setting up data source...")
    print(f"   Dataset: {activations_dataset}")
    print(f"   Location: {base_dir / activations_dataset}")

    # Each rank uses different shuffle seed for diversity
    train_source = TokenActivationsFromPartitionedStorage(
        storage=storage,
        dataset_name=activations_dataset,
        batch_size=batch_size,
        shuffle=False,
        seed=42 + rank,
    )

    print(f"   Batch size: {batch_size}")
    print(f"✅ Data source ready")

    return train_source


def setup_callbacks(config, is_main_process):
    """Setup training callbacks (W&B, checkpointing, etc.)."""
    callbacks = []

    # Checkpointing directory
    checkpoint_dir = Path(config['base_dir']) / config['checkpoints_dir']
    checkpoint_dir.mkdir(exist_ok=True, parents=True)
    print(f"\n💾 Checkpoints will be saved to: {checkpoint_dir}")

    # W&B logging (only on main process)
    tracking_config = config['training']['experiment_tracking']
    if tracking_config['enabled'] and tracking_config['backend'] == 'wandb' and is_main_process:
        # Create descriptive run name
        subj = config['model']['subj']
        sae_config = config['sae']

        run_name = (
            f"topk-sae-mindeye2-subj{subj:02d}-"
            f"k{sae_config['k']}-{sae_config['expansion_factor']}x-lr{config['training']['learning_rate']:.1e}"
        )

        callbacks.append(
            SAEWandBCallback(
                project=tracking_config['project'],
                name=run_name,
                group="mindeye2-sae-experiments",
                job_type="sae-training",
                log_every=config['training']['log_every'],
                eval_every=config['training']['eval_every'],
                dead_feature_threshold=sae_config['dead_feature_threshold']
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
    eval_acts = eval_batch.acts[:1000].to(device).half()  # Sample 1000 tokens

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


def load_checkpoint_metadata(checkpoint_path):
    """Load metadata JSON file associated with checkpoint."""
    metadata_path = str(checkpoint_path).replace('.pt', '_metadata.json')
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            return json.load(f)
    return None


def save_checkpoint_metadata(checkpoint_path, epochs_trained, total_epochs, config):
    """Save metadata JSON file with training information."""
    metadata_path = str(checkpoint_path).replace('.pt', '_metadata.json')
    metadata = {
        'epochs_trained': epochs_trained,
        'total_epochs': total_epochs,
        'learning_rate': config['training']['learning_rate'],
        'k': config['sae']['k'],
        'expansion_factor': config['sae']['expansion_factor'],
    }
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)


def get_checkpoint_path(base_dir, checkpoints_dir, lr, k, exp):
    """Generate checkpoint path from hyperparameters."""
    checkpoint_dir = Path(base_dir) / checkpoints_dir
    lr_str = str(lr).replace('.', '_').replace('-', '_').replace('+', '')
    checkpoint_path = checkpoint_dir / f"final_batch_topk_sae_k_{k}_expansion_{exp}x_lr_{lr_str}.pt"
    return checkpoint_path


def train_sae_pipeline(config_path, learning_rate=None, k=None, expansion_factor=None):
    """Main pipeline for SAE training with distributed support.
    
    Args:
        config_path: Path to configuration YAML file
        learning_rate: Optional learning rate (overrides config)
        k: Optional k value (overrides config)
        expansion_factor: Optional expansion factor (overrides config)
    """

    # Load configuration
    config = load_config(config_path)
    
    # Override hyperparameters if provided
    if learning_rate is not None:
        config['training']['learning_rate'] = float(learning_rate)
    if k is not None:
        config['sae']['k'] = int(k)
    if expansion_factor is not None:
        config['sae']['expansion_factor'] = int(expansion_factor)
    
    # Get hyperparameters
    lr = config['training']['learning_rate']
    k_val = config['sae']['k']
    exp = config['sae']['expansion_factor']
    
    # Determine checkpoint path
    checkpoint_path = get_checkpoint_path(
        config['base_dir'], 
        config['checkpoints_dir'], 
        lr, k_val, exp
    )
    
    # Determine number of epochs to train
    total_epochs = config['training']['n_epochs']
    epochs_trained = 0
    
    if checkpoint_path.exists():
        metadata = load_checkpoint_metadata(checkpoint_path)
        if metadata:
            epochs_trained = metadata.get('epochs_trained', 0)
            n_epochs_to_train = max(0, total_epochs - epochs_trained)
            print(f"\n📊 Checkpoint found: {checkpoint_path}")
            print(f"   Epochs already trained: {epochs_trained}/{total_epochs}")
            print(f"   Epochs to train now: {n_epochs_to_train}")
            
            if n_epochs_to_train == 0:
                print(f"✅ Training already complete! Skipping.")
                return
        else:
            n_epochs_to_train = total_epochs
            print(f"\n⚠️  Checkpoint exists but no metadata, training for {total_epochs} epochs")
    else:
        n_epochs_to_train = total_epochs
        print(f"\n🆕 No checkpoint found, training from scratch for {total_epochs} epochs")
    
    # Update config with actual epochs to train
    config['training']['n_epochs'] = n_epochs_to_train

    # Setup DDP if running in distributed mode
    rank, local_rank, world_size = setup_ddp()
    is_distributed = world_size > 1
    is_main_process = rank == 0

    if is_main_process:
        print("=" * 80)
        print("MindEye2 SAE Training Pipeline")
        print("=" * 80)
        if is_distributed:
            print(f"Training with DDP ({world_size} GPUs)")
        else:
            print("Training with Single GPU")
        print(f"Experiment: {config['experiment_name']}")
        print(f"Description: {config['description']}")
        print(f"Model: {config['model']['name']}")
        print(f"Subject: {config['model']['subj']}")
        print(f"SAE Input Dim: {config['sae']['d_in']}")
        print(f"SAE Features: {config['sae']['d_in'] * config['sae']['expansion_factor']:,}")
        print(f"Training Epochs: {config['training']['n_epochs']}")

    # Calculate per-GPU batch size
    global_batch_size = config['training']['batch_size']
    if is_distributed:
        batch_size = global_batch_size // world_size
        if is_main_process:
            print(f"\n🚀 Distributed Training:")
            print(f"   World size: {world_size}")
            print(f"   Rank: {rank}")
            print(f"   Local rank: {local_rank}")
            print(f"   Batch size per GPU: {batch_size}")
            print(f"   Global batch size: {global_batch_size}")
    else:
        batch_size = global_batch_size
        if is_main_process:
            print(f"\n🚀 Training:")
            print(f"   Batch size: {batch_size}")

    # Setup device
    device = f"cuda:{local_rank}" if is_distributed else config['training'].get('device', 'cuda')

    # Clear GPU memory
    torch.cuda.empty_cache()
    gc.collect()

    # Setup data source
    train_source = setup_data_source(config, batch_size, rank)
    print(f"Stats for train_source: {train_source.get_statistics()}")

    # Create SAE (load from checkpoint if it exists)
    checkpoint_to_load = str(checkpoint_path) if checkpoint_path.exists() else None
    sae = setup_sae(config, device, checkpoint_path=checkpoint_to_load)

    # Wrap SAE in DDP if distributed
    if is_distributed:
        sae = sae.to(device)
        sae = torch.nn.parallel.DistributedDataParallel(
            sae,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=True
        )
        if is_main_process:
            print("✅ SAE wrapped in DDP")

    # Setup callbacks
    callbacks, checkpoint_dir = setup_callbacks(config, is_main_process)
    
    # Train SAE
    if is_main_process:
        print("\n" + "=" * 80)
        print("Starting SAE Training")
        print("=" * 80)

    _history = train_sae(  # Training history (unused but returned by trainer)
        sae=sae,
        train_source=train_source,
        n_epochs=config['training']['n_epochs'],
        batch_size=batch_size,
        lr=float(config['training']['learning_rate']),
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
        workflow_config=None,  # Optional: pass config if needed
        is_distributed=is_distributed,
        rank=rank,
    )

    # Save final model (only on main process)
    if is_main_process:
        # Use the automatically determined checkpoint path
        final_model_path = checkpoint_path
        
        # Get underlying model if DDP-wrapped
        model_to_save = unwrap_ddp(sae)
        model_to_save.save_checkpoint(str(final_model_path))
        
        # Save metadata
        total_epochs_from_config = load_config(config_path)['training']['n_epochs']  # Get original total epochs
        new_epochs_trained = epochs_trained + n_epochs_to_train
        save_checkpoint_metadata(final_model_path, new_epochs_trained, total_epochs_from_config, load_config(config_path))
        
        print(f"\n💾 Final model saved to: {final_model_path}")
        print(f"   Total epochs trained: {new_epochs_trained} / {total_epochs_from_config}")

        # Evaluate SAE
        # eval_results = evaluate_sae(model_to_save, train_source, config, device)

        print("\n" + "=" * 80)
        print("🎉 SAE Training Complete!")
        print("=" * 80)
        print(f"Final model: {final_model_path}")
        print(f"Checkpoints: {checkpoint_dir}")
        print("=" * 80)

        # Cleanup DDP
        cleanup_ddp(world_size)

        # return model_to_save, eval_results, str(final_model_path)
    else:
        # Cleanup DDP
        cleanup_ddp(world_size)
        # return None, None, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SAE on MindEye2 activations")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration YAML file"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Learning rate (overrides config)"
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="TopK sparsity value (overrides config)"
    )
    parser.add_argument(
        "--expansion-factor",
        type=int,
        default=None,
        help="Expansion factor (overrides config)"
    )
    args = parser.parse_args()

    train_sae_pipeline(
        args.config,
        learning_rate=args.learning_rate,
        k=args.k,
        expansion_factor=args.expansion_factor
    )
