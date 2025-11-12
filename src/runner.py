"""
Unified workflow runner for SAE training on MindEye2 activations using Slurm.

Manages the complete workflow from activation harvesting to training using SlurmJobManager:
- harvest: Harvest prior_out activations (single or distributed)
- train: Single-GPU SAE training
- ddp: Multi-GPU DDP SAE training (if supported)
- status/logs/cancel: Job management

Usage:
    python runner.py harvest                      # Step 1: Harvest activations (single GPU)
    python runner.py harvest --distributed 4      # Step 1: Harvest with 4 GPUs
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

def submit_harvest(config: str = "config.yaml", n_gpus: int = 1):
    """
    Submit activation harvesting job.

    Can run on single GPU or distributed across multiple GPUs.

    Args:
        config: Path to config.yaml
        n_gpus: Number of GPUs (1 for single GPU, 4+ for distributed)
    """
    if n_gpus == 1:
        logger.info("Submitting single-GPU activation harvesting job...")
        job_name = "mindeye2_harvest"
        command = [
            "uv", "run", "python",
            "harvest_prior_activations.py",
            "--config",
            config,
        ]
    else:
        logger.info(f"Submitting distributed activation harvesting job ({n_gpus} GPUs)...")
        job_name = f"mindeye2_harvest_dist{n_gpus}"
        command = [
            "accelerate",
            "launch",
            f"--num_processes={n_gpus}",
            "--mixed_precision=fp16",
            "harvest_prior_activations.py",
            "--config",
            config,
            f"--n_gpus={n_gpus}",
        ]

    job_spec = JobSpec(
        name=job_name,
        command=command,
        resources=ResourceSpec(
            gpus=n_gpus,
            cpus_per_task=SLURM_CONFIG["harvest"]["cpus_per_task"],
            mem=SLURM_CONFIG["harvest"]["mem"],
            time=SLURM_CONFIG["harvest"]["time"],
        ),
        cwd=str(BASE_DIR),
        env={
            "PYTHONPATH": WORKSPACE,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
    )

    handle = job_manager.submit(job_spec)
    logger.info(f"✅ Harvest job submitted: {handle.job_id}")
    logger.info(f"   GPUs: {n_gpus}")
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
            "train_sae.py",
            "--config",
            config,
        ]
        resources = SLURM_CONFIG["train"]
    else:
        logger.info(f"Submitting DDP SAE training job ({n_gpus} GPUs)...")
        job_name = f"mindeye2_train_ddp{n_gpus}"
        command = [
            "accelerate",
            "launch",
            f"--num_processes={n_gpus}",
            "--mixed_precision=fp16",
            "train_sae.py",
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


def submit_full_pipeline(config: str = "config.yaml", harvest_gpus: int = 4, train_gpus: int = 4):
    """
    Submit complete pipeline: harvest → train.

    Waits for harvest to finish before submitting train.

    Args:
        config: Path to config.yaml
        harvest_gpus: GPUs for activation harvesting
        train_gpus: GPUs for SAE training
    """
    import time

    logger.info("=" * 80)
    logger.info("Submitting full MindEye2 SAE pipeline")
    logger.info("=" * 80)

    # Submit harvest job
    logger.info("\n[1/2] Submitting harvest job...")
    harvest_handle = submit_harvest(config=config, n_gpus=harvest_gpus)

    logger.info(f"Waiting for harvest job {harvest_handle.job_id} to complete before starting training...")
    spinner = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    i = 0
    while True:
        handle = job_manager.status(harvest_handle.job_id)
        status = getattr(handle, "status", None)
        # Statuses: PENDING, RUNNING, COMPLETED, FAILED, CANCELLED
        logger.info(f"\r{spinner[i%len(spinner)]} Harvest job {harvest_handle.job_id} status: {status}", end="", flush=True)
        if status == "COMPLETED":
            logger.info(f"\nHarvest job {harvest_handle.job_id} completed successfully.")
            break
        elif status in ("FAILED", "CANCELLED"):
            logger.error(f"\nHarvest job {harvest_handle.job_id} did not complete successfully. Status: {status}")
            return harvest_handle, None
        i += 1
        time.sleep(30)  # Poll every 30 seconds

    # Submit train job after harvest finishes
    logger.info(f"\n[2/2] Submitting training job after harvest job {harvest_handle.job_id} completes...")

    job_name = f"mindeye2_train_after_harvest"
    if train_gpus == 1:
        command = ["python", "train_sae.py", "--config", config]
        resources = SLURM_CONFIG["train"]
    else:
        command = [
            "accelerate", "launch",
            f"--num_processes={train_gpus}",
            "--mixed_precision=fp16",
            "train_sae.py", "--config", config
        ]
        resources = SLURM_CONFIG["train_ddp"]

    job_spec = JobSpec(
        name=job_name,
        command=command,
        resources=ResourceSpec(
            gpus=train_gpus,
            cpus_per_task=resources["cpus_per_task"],
            mem=resources["mem"],
            time=resources["time"],
        ),
        cwd=str(BASE_DIR),
        env={
            "PYTHONPATH": WORKSPACE,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
        # No depends_on argument; training waits for harvest here.
    )

    train_handle = job_manager.submit(job_spec)

    logger.info("\n" + "=" * 80)
    logger.info("✅ Full pipeline submitted!")
    logger.info("=" * 80)
    logger.info(f"Harvest job: {harvest_handle.job_id} ({harvest_gpus} GPUs)")
    logger.info(f"Training job: {train_handle.job_id} ({train_gpus} GPUs, submitted after harvest completion)")
    logger.info(f"\nTo check status:")
    logger.info(f"  python runner.py status --job-id {harvest_handle.job_id}")
    logger.info(f"  python runner.py status --job-id {train_handle.job_id}")

    return harvest_handle, train_handle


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
  # Harvest activations
  python runner.py harvest                           # Single GPU
  python runner.py harvest --distributed 4           # 4 GPUs distributed

  # Train SAE
  python runner.py train                             # Single GPU
  python runner.py train --gpus 4                    # 4 GPUs DDP

  # Full pipeline
  python runner.py pipeline --harvest-gpus 4 --train-gpus 4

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
        "--distributed",
        type=int,
        metavar="N",
        help="Number of GPUs for distributed harvest (default: 1)",
    )
    parser.add_argument(
        "--gpus",
        type=int,
        default=1,
        metavar="N",
        help="Number of GPUs for training (default: 1)",
    )
    parser.add_argument(
        "--harvest-gpus",
        type=int,
        default=4,
        metavar="N",
        help="Number of GPUs for harvest in pipeline mode (default: 4)",
    )
    parser.add_argument(
        "--train-gpus",
        type=int,
        default=4,
        metavar="N",
        help="Number of GPUs for training in pipeline mode (default: 4)",
    )
    parser.add_argument(
        "--job-id",
        type=str,
        help="Job ID for status/logs/cancel commands",
    )

    args = parser.parse_args()

    # Dispatch commands
    if args.command == "harvest":
        n_gpus = args.distributed if args.distributed else 1
        submit_harvest(config=args.config, n_gpus=n_gpus)

    elif args.command == "train":
        submit_train(config=args.config, n_gpus=args.gpus)

    elif args.command == "pipeline":
        submit_full_pipeline(
            config=args.config,
            harvest_gpus=args.harvest_gpus,
            train_gpus=args.train_gpus,
        )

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
