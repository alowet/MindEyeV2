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


def load_mindeye_model(config, device, subj_list):
    """
    Load trained MindEye2 model without retraining.
    Follows pattern from Train.ipynb for multi-subject models.
    """
    model_config = config['model']
    hidden_dim = model_config['hidden_dim']
    n_blocks = model_config['n_blocks']
    clip_seq_dim = model_config['clip_seq_dim']
    clip_emb_dim = model_config['clip_emb_dim']
    model_name = model_config['name']
    multi_subject = model_config.get('multi_subject', False)

    # Load voxel counts for all 8 subjects (needed for ridge layer)
    data_path = config['data_path']
    num_voxels_list = []

    if multi_subject:
        # Load voxel counts for ALL subjects (1-8) for ridge layer
        print("Loading multi-subject model - creating ridge layers for 8-1=7 subjects")
        for subj in subj_list:
            f = h5py.File(f'{data_path}/betas_all_subj0{subj}_fp32_renorm.hdf5', 'r')
            betas = f['betas'][:]
            num_voxels_list.append(betas[0].shape[-1])
            print(f"  num_voxels for subj0{subj}: {num_voxels_list[-1]}")
            f.close()
    else:
        # Single subject mode
        subj = config['model']['subj']
        f = h5py.File(f'{data_path}/betas_all_subj0{subj}_fp32_renorm.hdf5', 'r')
        betas = f['betas'][:]
        num_voxels_list.append(betas[0].shape[-1])
        print(f"num_voxels for subj0{subj}: {num_voxels_list[0]}")
        f.close()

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

    model.ridge = RidgeRegression(num_voxels_list, out_features=hidden_dim)
    print(f"✅ Ridge layer created with {len(num_voxels_list)} subject(s)")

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
        state_dict = checkpoint['model_state_dict']  # multisubject will be indexed 0-6 but in our case this corresponds to 2-8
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
    return model, num_voxels_list


def setup_data_loaders(config, subj_list):
    """
    Setup data loaders for all subjects following Train.ipynb pattern.
    Returns dict of dataloaders and voxels for each subject.
    """
    data_path = config['data_path']
    batch_size = config['activation_extraction']['batch_size']
    multi_subject = config['model'].get('multi_subject', False)

    # Per-subject batch size (will be concatenated across subjects)
    batch_size_per_subj = batch_size // len(subj_list)
    print(f"Batch size per subject: {batch_size_per_subj} (total: {batch_size})")

    # Setup split function
    def my_split_by_node(urls):
        return urls

    train_dls = {}
    voxels_dict = {}

    # Get number of sessions per subject
    if multi_subject:
        nsessions_allsubj = np.array([40, 40, 32, 30, 40, 32, 40, 30])
    else:
        nsessions_allsubj = [config['training_data']['num_sessions']]

    for s_idx, s in enumerate(subj_list):
        print(f"\n📂 Loading data for subj0{s}...")

        # Load betas (fMRI data)
        f = h5py.File(f'{data_path}/betas_all_subj0{s}_fp32_renorm.hdf5', 'r')
        betas = f['betas'][:]
        betas = torch.Tensor(betas).to("cpu").to(torch.float16)
        voxels_dict[f'subj0{s}'] = betas
        f.close()
        print(f"  Loaded {betas.shape[0]} betas with {betas.shape[-1]} voxels")

        # Determine number of sessions for this subject
        if multi_subject:
            num_sessions = nsessions_allsubj[s - 1]  # s is 1-indexed
        else:
            num_sessions = config['training_data']['num_sessions']

        # Setup WebDataset
        train_url = f"{data_path}/wds/subj0{s}/train/" + "{0.." + f"{num_sessions-1}" + "}.tar"
        print(f"  Training data URL: {train_url}")

        train_data = wds.WebDataset(train_url, resampled=True, nodesplitter=my_split_by_node)\
            .shuffle(750, initial=1500, rng=np.random.RandomState(42))\
            .decode("torch")\
            .rename(behav="behav.npy", past_behav="past_behav.npy",
                    future_behav="future_behav.npy", olds_behav="olds_behav.npy")\
            .to_tuple(*["behav", "past_behav", "future_behav", "olds_behav"])

        train_dls[f'subj0{s}'] = torch.utils.data.DataLoader(
            train_data,
            batch_size=batch_size_per_subj,
            shuffle=False,
            drop_last=False,
            pin_memory=True
        )
        print(f"  ✅ Data loader created for subj0{s}")

    return train_dls, voxels_dict


def harvest_activations(config_path, n_gpus):
    """Main function to harvest prior_out activations."""

    # Load configuration
    config = load_config(config_path)

    multi_subject = config['model']['multi_subject']
    if multi_subject:
        # Multi-subject mode: use all subjects except validation subject
        subj_list = np.arange(1, config['model']['nsubjects'] + 1)
        subj_list = subj_list[subj_list != config['model']['subj']]
        num_samples_per_epoch = (750 * 40) // n_gpus
    else:
        # Single subject mode
        subj_list = [config['model']['subj']]
        num_samples_per_epoch = (750 * config['training_data']['num_sessions']) // n_gpus

    print("subj_list:", subj_list)
    print("dividing batch size by num subjects, which will be concatenated across subjects...")
    batch_size_per_subj = config['activation_extraction']['batch_size'] // len(subj_list)
    num_iterations_per_epoch = num_samples_per_epoch // (batch_size_per_subj * len(subj_list))

    print(f"batch_size_per_subj = {batch_size_per_subj}, num_iterations = {num_iterations_per_epoch}, num_samples = {num_samples_per_epoch}")

    print("=" * 80)
    print("MindEye2 Activation Harvesting for SAE Training")
    print("=" * 80)
    print(f"Experiment: {config['experiment_name']}")
    print(f"Model: {config['model']['name']}")
    print(f"Multi-subject: {multi_subject}")
    print(f"Subjects: {subj_list}")
    print(f"Target dimension: {config['model']['d_model']} (CLIP embeddings)")

    # Setup accelerator for distributed processing
    accelerator = Accelerator(split_batches=False, mixed_precision="fp16")
    device = accelerator.device
    print(f"Device: {device}")
    print(f"Distributed: {accelerator.state.distributed_type != 'NO'}")
    print(f"World size: {accelerator.state.num_processes}")

    # Load model
    print("\n📦 Loading MindEye2 model...")
    model, num_voxels_list = load_mindeye_model(config, device, subj_list)

    # Setup data loaders for all subjects
    print("\n📂 Setting up data loaders...")
    train_dls, voxels_dict = setup_data_loaders(config, subj_list)

    # Prepare model and dataloaders with accelerator
    train_dls_list = [train_dls[f'subj0{s}'] for s in subj_list]
    model, *train_dls_list = accelerator.prepare(model, *train_dls_list)

    # Setup activation storage (only on main process)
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
        allow_overwrite=True
    )

    print(f"✅ Storage initialized at: {base_dir / config['activation_extraction']['activations_dataset']}")

    # Extract activations
    print("\n🔄 Extracting prior_out activations...")
    print(f"Expected shape per sample: [256, {config['model']['d_model']}] -> flattened to token-level")

    total_tokens = 0
    total_samples = 0
    clip_seq_dim = config['model']['clip_seq_dim']

    # Create iterators for all subject dataloaders
    train_iters = [iter(dl) for dl in train_dls_list]

    # Create progress bar (only on main process)
    if accelerator.is_main_process:
        pbar = tqdm(desc="Processing batches", unit="batch", total=num_iterations_per_epoch)

    # Single loop: process each batch from all subjects and write immediately
    for train_i in range(num_iterations_per_epoch):
        try:
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
                voxel_list = []
                image_idx_list = []

                # Collect batches from all subjects
                for s_idx, (s, train_iter) in enumerate(zip(subj_list, train_iters)):
                    while True:
                        try:
                            behav, _, _, _ = next(train_iter)
                        except StopIteration:
                            # Reset iterator if we run out
                            train_iters[s_idx] = iter(train_dls_list[s_idx])
                            behav, _, _, _ = next(train_iters[s_idx])

                        # Get image indices
                        image_idx = behav[:, 0, 0].cpu().long().numpy()
                        image, image_sorted_idx = np.unique(image_idx, return_index=True)

                        # Skip if duplicates (hdf5 can't handle duplicate indexing)
                        if len(image) != len(image_idx):
                            continue

                        # Valid batch, break out of while loop
                        break

                    # Load voxels for current batch, matching sorted indexing
                    voxel_idx = behav[:, 0, 5].cpu().long().numpy()
                    voxel_sorted_idx = voxel_idx[image_sorted_idx]
                    voxel = voxels_dict[f'subj0{s}'][voxel_sorted_idx]
                    voxel = torch.Tensor(voxel).unsqueeze(1).to(device)

                    voxel_list.append(voxel)
                    image_idx_list.append(image_idx)

                # Process through model
                voxel_ridge_list = [model.ridge(voxel_list[si], si) for si in range(len(subj_list))]
                voxel_ridge = torch.cat(voxel_ridge_list, dim=0)
                backbone, _, _ = model.backbone(voxel_ridge)

                prior_out = model.diffusion_prior.p_sample_loop(
                    backbone.shape,
                    text_cond=dict(text_embed=backbone),
                    cond_scale=1.,
                    timesteps=20
                )

                # Concatenate image indices across subjects for this batch
                image_idx_concat = np.concatenate(image_idx_list, axis=0)

                # Flatten to token-level: [batch, 256, 1664] -> [batch * 256, 1664]
                activations_flat = prior_out.reshape(-1, prior_out.shape[-1])  # [batch*256, 1664]

                # Create provenance: repeat each image index 256 times (one per token)
                provenance_flat = np.repeat(image_idx_concat, clip_seq_dim)
                loc_flat = np.tile(np.arange(clip_seq_dim), prior_out.shape[0])

                # Create TokenActivations object for this batch
                token_activations = TokenActivations(
                    acts=activations_flat.cpu(),
                    labels=None,
                    sequence_ids=list(zip(provenance_flat, loc_flat)) if config['activation_extraction']['store_provenance'] else None,
                )

                # Store activations batchwise
                success = activation_writer.add_activations_batch(token_activations)

                if success:
                    batch_size = prior_out.shape[0]
                    total_samples += batch_size
                    total_tokens += activations_flat.shape[0]
                else:
                    print(f"⚠️ Failed to store batch {train_i}")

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
            print(f"❌ Error processing batch {train_i}: {e}")
            import traceback
            traceback.print_exc()
            torch.cuda.empty_cache()
            continue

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
    parser.add_argument(
        "--n_gpus",
        type=int,
        default=1,
        help="Number of GPUs to use"
    )
    args = parser.parse_args()

    harvest_activations(args.config, args.n_gpus)
