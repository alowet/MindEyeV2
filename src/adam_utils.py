import yaml
import torch
import torch.nn as nn
import h5py
import os
import numpy as np
import webdataset as wds
from models import PriorNetwork, BrainDiffusionPrior, BrainNetwork

def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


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

def load_data(config, subj_list, train_iters, train_dls_list, voxels_dict):
    
    voxel_list = []
    image_idx_list = []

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

            # Skip if duplicates
            if len(image) != len(image_idx):
                continue

            # Valid batch, break out of while loop
            break

        # Load voxels for current batch
        voxel_idx = behav[:, 0, 5].cpu().long().numpy()
        voxel_sorted_idx = voxel_idx[image_sorted_idx]
        voxel = voxels_dict[f'subj0{s}'][voxel_sorted_idx]
        voxel = torch.Tensor(voxel).unsqueeze(1).to(config["training"]["device"]).float()  # Ensure float32

        voxel_list.append(voxel)
        image_idx_list.extend(image_idx)

    return voxel_list, image_idx_list

# Function to map voxels to SAE features (with optional differentiable path)
def voxels_to_prior_out(model, voxel_list, subj_list, timesteps=10, differentiable=False):
    """
    Convert voxel_list to SAE features through differentiable path.
    
    Args:
        voxel_list: List of voxel tensors, one per subject [batch_i, 1, num_voxels_i]
        subj_list: List of subject indices
        use_prior_out: If True, try to use prior_out (may fail if not differentiable)
    
    Returns:
        features: SAE features [total_batch * seq_len, num_features]
    """
    # Ridge layer: voxels -> hidden_dim
    voxel_ridge_list = [model.ridge(voxel_list[si], si) for si in range(len(subj_list))]
    voxel_ridge = torch.cat(voxel_ridge_list, dim=0)
    
    # Backbone: hidden_dim -> clip_emb_dim * clip_seq_dim
    backbone, _, _ = model.backbone(voxel_ridge)
    
    prior_out = model.diffusion_prior.p_sample_loop(
        backbone.shape,
        text_cond=dict(text_embed=backbone),
        cond_scale=1.0,
        timesteps=timesteps,
        differentiable=differentiable
    )

    return prior_out
