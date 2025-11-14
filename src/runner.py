"""
Unified workflow runner for SAE training on MindEye2 activations using Slurm.

Manages the complete workflow from activation harvesting to training using SlurmJobManager:
- harvest: Harvest prior_out activations (single or array job)
- train: Single-GPU SAE training
- ddp: Multi-GPU DDP SAE training (if supported)
- status/logs/cancel: Job management

Usage:
    python runner.py harvest                      # Step 1: Harvest activations (single GPU)
    python runner.py harvest --partitions 4      # Step 1: Harvest with 4 GPUs
    python runner.py train                        # Step 2: Train SAE (single GPU)
    python runner.py train --gpus 4               # Step 2: Train SAE (4 GPU DDP)
    python runner.py status --job-id <ID>         # Check job status
    python runner.py logs --job-id <ID>           # View job logs
    python runner.py cancel --job-id <ID>         # Cancel job

Configuration:
    Edit the SLURM_CONFIG section below to match your cluster setup.
"""

import logging
import argparse
from pathlib import Path

from goodfire_core.compute.interfaces import JobSpec, ResourceSpec
from goodfire_core.compute.slurm import SlurmJobManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# SLURM CONFIGURATION - EDIT THIS FOR YOUR CLUSTER
# ============================================================================

SLURM_CONFIG = {
    # Job manager settings
    "scratch_dir": "./slurm_jobs",  # Temporary job files
    "default_partition": "h200-reserved",  # Your GPU partition name
    "default_account": None,  # Set if you have a SLURM account (e.g., "mylab")

    # Resource defaults for each job type
    "harvest": {
        "cpus_per_task": "8",
        "mem": "64G",  # MindEye2 needs ~30GB GPU + activation storage
        "time": "04:00:00",  # 4 hours should be sufficient for 40 sessions
    },
    "train": {
        "cpus_per_task": "8",
        "mem": "128G",  # SAE training needs more memory
        "time": "08:00:00",  # Single epoch typically ~1-2 hours
    },
    "train_ddp": {
        "cpus_per_task": "32",  # More CPUs for multi-GPU
        "mem": "256G",
        "time": "12:00:00",
    },
}

# ============================================================================
# JOB MANAGER INITIALIZATION
# ============================================================================

job_manager = SlurmJobManager(
    scratch_dir=SLURM_CONFIG["scratch_dir"],
    default_partition=SLURM_CONFIG["default_partition"],
    default_account=SLURM_CONFIG["default_account"],
)

# Base directory for the workflow
BASE_DIR = Path(__file__).parent
WORKSPACE = str(Path(__file__).parent)


# ============================================================================
# JOB SUBMISSION FUNCTIONS
# ============================================================================

def submit_harvest(config: str = "config.yaml", n_partitions: int = None):
    """
    Submit activation harvesting job using SLURM array for partitioning.

    Each partition processes a slice of the data independently using partition keys.
    This is more efficient than accelerate for data parallelism.

    Args:
        config: Path to config.yaml
        n_partitions: Number of partitions (default: n_shards from config)
    """
    # Load config to get n_shards if not specified
    if n_partitions is None:
        import yaml
        with open(Path(BASE_DIR) / config, 'r') as f:
            cfg = yaml.safe_load(f)
        n_partitions = cfg['activation_extraction']['n_shards']

    logger.info(f"Submitting SLURM array job for activation harvesting ({n_partitions} partitions)...")

    job_name = f"mindeye2_harvest_array"
    command = [
        "uv", "run", "python",
        "harvest_prior_activations.py",
        "--config",
        config,
        # partition-key will come from SLURM_ARRAY_TASK_ID
    ]

    job_spec = JobSpec(
        name=job_name,
        command=command,
        resources=ResourceSpec(
            gpus=1,  # Each partition gets 1 GPU
            cpus_per_task=SLURM_CONFIG["harvest"]["cpus_per_task"],
            mem=SLURM_CONFIG["harvest"]["mem"],
            time=SLURM_CONFIG["harvest"]["time"],
        ),
        cwd=str(BASE_DIR),
        env={
            "PYTHONPATH": WORKSPACE,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
        array=n_partitions,  # Number of array tasks
    )

    handle = job_manager.submit(job_spec)
    logger.info(f"✅ Harvest SLURM array job submitted: {handle.job_id}")
    logger.info(f"   Partitions: {n_partitions} (array 0-{n_partitions-1})")
    logger.info(f"   GPUs per partition: 1")
    logger.info(f"   Status: {handle.status}")
    logger.info(f"   {handle.message}")
    logger.info(f"\nTo check status: python runner.py status --job-id {handle.job_id}")
    logger.info(f"To view logs:    python runner.py logs --job-id {handle.job_id}")

    return handle


def submit_train(config: str = "config.yaml", n_gpus: int = 1):
    """
    Submit SAE training job.

    Args:
        config: Path to config.yaml
        n_gpus: Number of GPUs (1 for single GPU, 4+ for DDP)
    """
    if n_gpus == 1:
        logger.info("Submitting single-GPU SAE training job...")
        job_name = "mindeye2_train"
        command = [
            "uv", "run", "python",
            "train_prior_sae.py",
            "--config",
            config,
        ]
        resources = SLURM_CONFIG["train"]
    else:
        logger.info(f"Submitting DDP SAE training job ({n_gpus} GPUs)...")
        job_name = f"mindeye2_train_ddp{n_gpus}"
        command = [
            "torchrun",
            "--nnodes=1",
            f"--nproc_per_node={n_gpus}",   # number of GPUs per node
            "train_prior_sae.py",
            "--config",
            config,
        ]
        resources = SLURM_CONFIG["train_ddp"]

    job_spec = JobSpec(
        name=job_name,
        command=command,
        resources=ResourceSpec(
            gpus=n_gpus,
            cpus_per_task=resources["cpus_per_task"],
            mem=resources["mem"],
            time=resources["time"],
        ),
        cwd=str(BASE_DIR),
        env={
            "PYTHONPATH": WORKSPACE,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
    )

    handle = job_manager.submit(job_spec)
    logger.info(f"✅ Training job submitted: {handle.job_id}")
    logger.info(f"   GPUs: {n_gpus}")
    logger.info(f"   Status: {handle.status}")
    logger.info(f"   {handle.message}")
    logger.info(f"\nTo check status: python runner.py status --job-id {handle.job_id}")
    logger.info(f"To view logs:    python runner.py logs --job-id {handle.job_id}")

    return handle

# ============================================================================
# JOB MANAGEMENT FUNCTIONS
# ============================================================================

def get_status(job_id: str):
    """Get status of a job."""
    logger.info(f"Checking status of job {job_id}...")
    handle = job_manager.status(job_id)
    logger.info(f"\nJob {job_id}:")
    logger.info(f"  Status: {handle.status}")
    logger.info(f"  {handle.message}")
    return handle


def get_logs(job_id: str):
    """Get logs from a job."""
    logger.info(f"Fetching logs for job {job_id}...\n")
    logs = job_manager.get_job_logs(job_id)
    print(logs)
    return logs


def cancel_job(job_id: str):
    """Cancel a job."""
    logger.info(f"Cancelling job {job_id}...")
    job_manager.cancel(job_id)
    logger.info(f"✅ Job {job_id} cancelled")


# ============================================================================
# MAIN CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="MindEye2 SAE workflow runner for Slurm clusters",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Harvest activations (SLURM array job with partitions)
  python runner.py harvest                           # Default partitions from config
  python runner.py harvest --partitions 20           # 20 partitions (20 GPUs)

  # Train SAE
  python runner.py train                             # Single GPU
  python runner.py train --gpus 4                    # 4 GPUs DDP

  # Job management
  python runner.py status --job-id 12345
  python runner.py logs --job-id 12345
  python runner.py cancel --job-id 12345
        """
    )

    parser.add_argument(
        "command",
        choices=["harvest", "train", "pipeline", "status", "logs", "cancel"],
        help="Command to run",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--partitions",
        type=int,
        metavar="N",
        help="Number of partitions for harvest array job (default: n_shards from config)",
    )
    parser.add_argument(
        "--gpus",
        type=int,
        default=1,
        metavar="N",
        help="Number of GPUs for training (default: 1)",
    )

    parser.add_argument(
        "--job-id",
        type=str,
        help="Job ID for status/logs/cancel commands",
    )

    args = parser.parse_args()

    # Dispatch commands
    if args.command == "harvest":
        submit_harvest(config=args.config, n_partitions=args.partitions)

    elif args.command == "train":
        submit_train(config=args.config, n_gpus=args.gpus)

    elif args.command == "status":
        if not args.job_id:
            logger.error("❌ --job-id required for status command")
            parser.print_help()
            return 1
        get_status(args.job_id)

    elif args.command == "logs":
        if not args.job_id:
            logger.error("❌ --job-id required for logs command")
            parser.print_help()
            return 1
        get_logs(args.job_id)

    elif args.command == "cancel":
        if not args.job_id:
            logger.error("❌ --job-id required for cancel command")
            parser.print_help()
            return 1
        cancel_job(args.job_id)

    return 0


if __name__ == "__main__":
    exit(main())
