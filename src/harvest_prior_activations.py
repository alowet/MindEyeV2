"""
Harvest MindEye2 prior_out activations for SAE training.

This script:
1. Loads trained MindEye2 model (no retraining)
2. Extracts prior_out activations [batch, 256, 1664] from diffusion prior
3. Stores token-level activations with COCO image provenance
4. Supports distributed processing with accelerate

Usage:
    python harvest_prior_activations.py --config config.yaml

Or with accelerate for distributed:
    accelerate launch --num_processes=4 harvest_prior_activations.py --config config.yaml
"""

import os
import argparse
import numpy as np
import h5py
from tqdm import tqdm
import yaml
from pathlib import Path

import torch
import torch.nn as nn
import webdataset as wds
from accelerate import Accelerator

# Custom functions - models.py contains PriorNetwork, BrainDiffusionPrior, etc.
from models import PriorNetwork, BrainDiffusionPrior, BrainNetwork

# Goodfire Core for activation storage
from goodfire_core.storage import FilesystemStorage
from goodfire_core.storage.sharding.shard_writer import TokenShardWriter
from goodfire_core.data import TokenActivations


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


class PriorOutputHook:
    """Hook to capture diffusion prior outputs."""
    def __init__(self):
        self.activations = None

    def __call__(self, module, input, output):
        """Capture the output of diffusion prior p_sample_loop."""
        self.activations = output

    def clear(self):
        """Clear stored activations."""
        self.activations = None


def load_mindeye_model(config, device):
    """
    Load trained MindEye2 model without retraining.
    Follows pattern from recon_inference.ipynb.
    """
    model_config = config['model']
    subj = model_config['subj']
    hidden_dim = model_config['hidden_dim']
    n_blocks = model_config['n_blocks']
    clip_seq_dim = model_config['clip_seq_dim']
    clip_emb_dim = model_config['clip_emb_dim']
    model_name = model_config['name']

    # Load voxel count
    data_path = config['data_path']
    f = h5py.File(f'{data_path}/betas_all_subj0{subj}_fp32_renorm.hdf5', 'r')
    betas = f['betas'][:]
    num_voxels = betas[0].shape[-1]
    f.close()
    print(f"num_voxels for subj0{subj}: {num_voxels}")

    # Create model structure (same as in training)
    class MindEyeModule(nn.Module):
        def __init__(self):
            super(MindEyeModule, self).__init__()
        def forward(self, x):
            return x

    model = MindEyeModule()

    # Ridge regression layer
    class RidgeRegression(torch.nn.Module):
        def __init__(self, input_sizes, out_features):
            super(RidgeRegression, self).__init__()
            self.out_features = out_features
            self.linears = torch.nn.ModuleList([
                torch.nn.Linear(input_size, out_features) for input_size in input_sizes
            ])
        def forward(self, x, subj_idx):
            out = self.linears[subj_idx](x[:,0]).unsqueeze(1)
            return out

    model.ridge = RidgeRegression([num_voxels], out_features=hidden_dim)

    # Backbone
    # NOTE: Must set blurry_recon=True to match checkpoint structure, even though we don't use it
    model.backbone = BrainNetwork(
        h=hidden_dim,
        in_dim=hidden_dim,
        seq_len=1,
        n_blocks=n_blocks,
        clip_size=clip_emb_dim,
        out_dim=clip_emb_dim * clip_seq_dim,
        blurry_recon=True  # Must match training config for checkpoint loading
    )

    # Diffusion prior
    out_dim = clip_emb_dim
    depth = 6
    dim_head = 52
    heads = clip_emb_dim // 52
    timesteps = 100

    prior_network = PriorNetwork(
        dim=out_dim,
        depth=depth,
        dim_head=dim_head,
        heads=heads,
        causal=False,
        num_tokens=clip_seq_dim,
        learned_query_mode="pos_emb"
    )

    model.diffusion_prior = BrainDiffusionPrior(
        net=prior_network,
        image_embed_dim=out_dim,
        condition_on_text_encodings=False,
        timesteps=timesteps,
        cond_drop_prob=0.2,
        image_embed_scale=None,
    )

    # Load trained checkpoint
    tag = 'last'
    outdir = os.path.abspath(f'./train_logs/{model_name}')
    print(f"\n---loading {outdir}/{tag}.pth ckpt---\n")

    try:
        checkpoint = torch.load(outdir + f'/{tag}.pth', map_location='cpu')
        state_dict = checkpoint['model_state_dict']
        model.load_state_dict(state_dict, strict=True)  # strict=True since we now match the architecture
        del checkpoint
        print("✅ Checkpoint loaded successfully")
    except FileNotFoundError:
        print(f"❌ Checkpoint not found at {outdir}/{tag}.pth")
        print("Trying deepspeed format...")
        import deepspeed
        state_dict = deepspeed.utils.zero_to_fp32.get_fp32_state_dict_from_zero_checkpoint(
            checkpoint_dir=outdir, tag=tag
        )
        model.load_state_dict(state_dict, strict=True)
        del state_dict
        print("✅ Checkpoint loaded from deepspeed format")
    except RuntimeError as e:
        if "state_dict" in str(e):
            print(f"❌ Error loading checkpoint: {e}")
            print("\nTrying with strict=False to handle architecture mismatch...")
            checkpoint = torch.load(outdir + f'/{tag}.pth', map_location='cpu')
            state_dict = checkpoint['model_state_dict']
            model.load_state_dict(state_dict, strict=False)
            del checkpoint
            print("✅ Checkpoint loaded with strict=False")
        else:
            raise e

    model.to(device)
    model.eval()
    model.requires_grad_(False)

    print(f"✅ MindEye2 model loaded and ready")
    return model, num_voxels


def setup_data_loader(config, subj, num_voxels, accelerator):
    """
    Setup data loader following Train.ipynb pattern.
    """
    data_path = config['data_path']
    num_sessions = config['training_data']['num_sessions']
    batch_size = config['activation_extraction']['batch_size']

    # Load betas (fMRI data)
    f = h5py.File(f'{data_path}/betas_all_subj0{subj}_fp32_renorm.hdf5', 'r')
    betas = f['betas'][:]
    betas = torch.Tensor(betas).to("cpu").to(torch.float16)
    voxels = {f'subj0{subj}': betas}
    f.close()

    # Setup WebDataset
    def my_split_by_node(urls):
        return urls

    train_url = f"{data_path}/wds/subj0{subj}/train/" + "{0.." + f"{num_sessions-1}" + "}.tar"
    print(f"Training data URL: {train_url}")

    train_data = wds.WebDataset(train_url, resampled=True, nodesplitter=my_split_by_node)\
        .shuffle(750, initial=1500, rng=np.random.RandomState(42))\
        .decode("torch")\
        .rename(behav="behav.npy", past_behav="past_behav.npy",
                future_behav="future_behav.npy", olds_behav="olds_behav.npy")\
        .to_tuple(*["behav", "past_behav", "future_behav", "olds_behav"])

    train_dl = torch.utils.data.DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=True
    )

    print(f"✅ Data loader created with batch_size={batch_size}")

    return train_dl, voxels


def harvest_activations(config_path):
    """Main function to harvest prior_out activations."""

    # Load configuration
    config = load_config(config_path)
    print("=" * 80)
    print("MindEye2 Activation Harvesting for SAE Training")
    print("=" * 80)
    print(f"Experiment: {config['experiment_name']}")
    print(f"Model: {config['model']['name']}")
    print(f"Subject: {config['model']['subj']}")
    print(f"Target dimension: {config['model']['d_model']} (CLIP embeddings)")

    # Setup accelerator for distributed processing
    accelerator = Accelerator(split_batches=False, mixed_precision="fp16")
    device = accelerator.device
    print(f"Device: {device}")
    print(f"Distributed: {accelerator.state.distributed_type != 'NO'}")
    print(f"World size: {accelerator.state.num_processes}")

    # Load model
    print("\n📦 Loading MindEye2 model...")
    model, num_voxels = load_mindeye_model(config, device)

    # Setup data loader
    print("\n📂 Setting up data loader...")
    subj = config['model']['subj']
    train_dl, voxels = setup_data_loader(config, subj, num_voxels, accelerator)

    # Prepare with accelerator
    model, train_dl = accelerator.prepare(model, train_dl)

    # Setup activation storage
    print("\n💾 Setting up activation storage...")
    base_dir = Path(config['base_dir'])
    storage = FilesystemStorage(base_dir)

    activation_writer = TokenShardWriter(
        storage=storage,
        dataset_name=config['activation_extraction']['activations_dataset'],
        d_model=config['model']['d_model'],  # 1664
        n_shards=config['activation_extraction']['n_shards'],
        buffer_size=config['activation_extraction']['buffer_size'],
        dtype=config['model']['dtype'],
        store_labels=False,  # No labels needed for SAE
        store_provenance=config['activation_extraction']['store_provenance'],  # Store image indices
    )

    print(f"✅ Storage initialized at: {base_dir / config['activation_extraction']['activations_dataset']}")

    # Extract activations
    print("\n🔄 Extracting prior_out activations...")
    print(f"Expected shape per sample: [256, {config['model']['d_model']}] -> flattened to token-level")

    total_tokens = 0
    total_samples = 0
    clip_seq_dim = config['model']['clip_seq_dim']

    # Create progress bar (only on main process)
    if accelerator.is_main_process:
        pbar = tqdm(desc="Processing batches", unit="batch")

    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
        for batch_idx, (behav, past_behav, future_behav, old_behav) in enumerate(train_dl):
            try:
                # Get voxel data and image indices
                voxel_idx = behav[:, 0, 5].cpu().long().numpy()
                image_idx = behav[:, 0, 0].cpu().long().numpy()  # COCO image indices

                batch_voxels = voxels[f'subj0{subj}'][voxel_idx]
                batch_voxels = torch.Tensor(batch_voxels).unsqueeze(1).to(device)

                # Forward through model to get prior_out
                # This follows the inference pattern from recon_inference.ipynb
                voxel_ridge = model.ridge(batch_voxels, 0)
                backbone, clip_voxels, _ = model.backbone(voxel_ridge)

                # Get prior_out via p_sample_loop
                # Shape: [batch_size, 256, 1664]
                prior_out = model.diffusion_prior.p_sample_loop(
                    backbone.shape,
                    text_cond=dict(text_embed=backbone),
                    cond_scale=1.,
                    timesteps=20  # Fast sampling for activation extraction
                )

                # Flatten to token-level: [batch_size, 256, 1664] -> [batch_size * 256, 1664]
                batch_size = prior_out.shape[0]
                activations_flat = prior_out.reshape(-1, prior_out.shape[-1])  # [batch*256, 1664]

                # Create provenance: repeat each image index 256 times (one per token)
                # Shape: [batch_size * 256]
                provenance_flat = np.repeat(image_idx, clip_seq_dim)

                # Create TokenActivations object
                token_activations = TokenActivations(
                    acts=activations_flat.cpu(),
                    labels=None,
                    sequence_ids=provenance_flat if config['activation_extraction']['store_provenance'] else None,
                )

                # Store activations
                success = activation_writer.add_activations_batch(token_activations)

                if success:
                    total_samples += batch_size
                    total_tokens += activations_flat.shape[0]
                else:
                    print(f"⚠️ Failed to store batch {batch_idx}")

                # Update progress bar
                if accelerator.is_main_process:
                    pbar.update(1)
                    pbar.set_postfix({
                        'samples': total_samples,
                        'tokens': total_tokens,
                        'shape': f"[{activations_flat.shape[0]}, {activations_flat.shape[1]}]"
                    })

                # Clear GPU memory
                torch.cuda.empty_cache()

            except Exception as e:
                print(f"❌ Error processing batch {batch_idx}: {e}")
                import traceback
                traceback.print_exc()
                torch.cuda.empty_cache()
                continue

    if accelerator.is_main_process:
        pbar.close()

    # Finalize storage
    print("\n🔄 Finalizing activation storage...")
    activation_writer.finalize()

    print("\n" + "=" * 80)
    print("✅ Activation extraction complete!")
    print("=" * 80)
    print(f"Total samples processed: {total_samples:,}")
    print(f"Total tokens extracted: {total_tokens:,}")
    print(f"Shape per token: [{config['model']['d_model']}]")
    print(f"Provenance stored: {config['activation_extraction']['store_provenance']}")
    print(f"Storage location: {base_dir / config['activation_extraction']['activations_dataset']}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Harvest MindEye2 prior_out activations")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration YAML file"
    )
    args = parser.parse_args()

    harvest_activations(args.config)
