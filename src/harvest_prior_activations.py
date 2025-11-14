"""
Harvest MindEye2 prior_out activations for SAE training.

This script:
1. Loads trained MindEye2 model (no retraining)
2. Extracts prior_out activations [batch, 256, 1664] from diffusion prior
3. Stores token-level activations with COCO image provenance
4. Supports distributed processing via SLURM array jobs with partition keys

Usage:
    python harvest_prior_activations.py --config config.yaml --partition-key 0

Or as SLURM array job (partition key from SLURM_ARRAY_TASK_ID):
    python runner.py harvest --partitions $N_PROC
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

# Custom functions - models.py contains PriorNetwork, BrainDiffusionPrior, etc.
from models import PriorNetwork, BrainDiffusionPrior, BrainNetwork

# Goodfire Core for activation storage
from goodfire_core.storage import FilesystemStorage
from goodfire_core.storage.sharding.shard_writer import TokenShardWriter
from goodfire_core.data import TokenActivations

from adam_utils import *

def harvest_activations(config_path, partition_key=0):
    """Main function to harvest prior_out activations."""

    # Load configuration
    config = load_config(config_path)

    multi_subject = config['model']['multi_subject']
    if multi_subject:
        # Multi-subject mode: use all subjects except validation subject
        subj_list = np.arange(1, config['model']['nsubjects'] + 1)
        subj_list = subj_list[subj_list != config['model']['subj']]
        num_samples_per_subject = 750 * 40  # Total samples for each subject
    else:
        # Single subject mode
        subj_list = [config['model']['subj']]
        num_samples_per_subject = 750 * config['training_data']['num_sessions']  # 750 samples per session

    print("subj_list:", subj_list)
    print("dividing batch size by num subjects, which will be concatenated across subjects...")
    batch_size_per_subj = config['activation_extraction']['batch_size'] // len(subj_list)

    # Total iterations to process all data; denominator gives the effective batch size; all subjects are processed in parallel
    total_iterations = num_samples_per_subject // batch_size_per_subj

    # Calculate this partition's slice; get environment variable from number of array tasks
    n_partitions = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "1"))
    iters_per_partition = total_iterations // n_partitions
    start_iter = partition_key * iters_per_partition
    end_iter = start_iter + iters_per_partition if partition_key < n_partitions - 1 else total_iterations
    num_iterations_per_epoch = end_iter - start_iter

    print(f"batch_size_per_subj = {batch_size_per_subj}, total_iterations = {total_iterations}")
    print(f"Partition {partition_key}: iterations {start_iter}:{end_iter} ({num_iterations_per_epoch} iterations)")

    print("=" * 80)
    print("MindEye2 Activation Harvesting for SAE Training")
    print("=" * 80)
    print(f"Partition: {partition_key}/{n_partitions}")
    print(f"Experiment: {config['experiment_name']}")
    print(f"Model: {config['model']['name']}")
    print(f"Multi-subject: {multi_subject}")
    print(f"Subjects: {subj_list}")
    print(f"Target dimension: {config['model']['d_model']} (CLIP embeddings)")

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    print("\n📦 Loading MindEye2 model...")
    model, num_voxels_list = load_mindeye_model(config, device, subj_list)

    # Setup data loaders for all subjects
    print("\n📂 Setting up data loaders...")
    train_dls, voxels_dict = setup_data_loaders(config, subj_list)

    # Get list of dataloaders for each subject
    train_dls_list = [train_dls[f'subj0{s}'] for s in subj_list]

    # Setup activation storage for this partition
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
        partition_key=partition_key,  # Creates partition_N/ subdirectory
        allow_overwrite=False
    )

    print(f"✅ Storage initialized at: {base_dir / config['activation_extraction']['activations_dataset']}")

    # Extract activations
    print("\n🔄 Extracting prior_out activations...")
    # print(f"Expected shape per sample: [256, {config['model']['d_model']}] -> flattened to token-level")

    total_tokens = 0
    total_samples = 0
    clip_seq_dim = config['model']['clip_seq_dim']

    # Create iterators for all subject dataloaders
    train_iters = [iter(dl) for dl in train_dls_list]

    # Skip to this partition's starting iteration
    print(f"\n⏭️  Skipping to iteration {start_iter}...")
    for skip_i in range(start_iter):
        for s_idx, train_iter in enumerate(train_iters):
            try:
                _ = next(train_iter)
            except StopIteration:
                train_iters[s_idx] = iter(train_dls_list[s_idx])
                _ = next(train_iters[s_idx])

    # Create progress bar
    pbar = tqdm(desc=f"Partition {partition_key}", total=num_iterations_per_epoch)

    # Single loop: process each batch from all subjects and write immediately
    print(f"Processing {num_iterations_per_epoch} batches in partition {partition_key}")
    for train_i in range(num_iterations_per_epoch):
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.float16):
            
            # load data
            voxel_list, image_idx_list = load_data(config, subj_list, train_iters, train_dls_list, voxels_dict)

            # process through model
            prior_out = voxels_to_prior_out(model, voxel_list, subj_list, timesteps=20, differentiable=False)

            # concatenate image indices across subjects for this batch
            image_idx_concat = np.concatenate(image_idx_list, axis=0)

            # create TokenActivations object for this batch
            token_activations = TokenActivations(
                acts=prior_out.cpu(),
                labels=None,
                sequence_ids=image_idx_concat
            )

            # store activations batchwise
            success = activation_writer.add_activations_batch(token_activations)

            if success:
                batch_size = prior_out.shape[0]
                total_samples += batch_size
                total_tokens += prior_out.shape[0] * prior_out.shape[1]
            else:
                print(f"⚠️ Failed to store batch {train_i}")

            # Update progress bar
            pbar.update(1)
            pbar.set_postfix({
                'samples': total_samples,
                'tokens': total_tokens,
                'shape': f"[{prior_out.shape[0]}, {prior_out.shape[1]}]"
            })

            # Clear GPU memory
            torch.cuda.empty_cache()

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
        "--partition-key",
        type=int,
        default=None,
        help="Partition key for distributed processing (default: from SLURM_ARRAY_TASK_ID or 0)"
    )
    args = parser.parse_args()

    # Get partition key from args or environment (SLURM array job)
    partition_key = (
        args.partition_key
        if args.partition_key is not None
        else int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    )

    harvest_activations(args.config, partition_key)
