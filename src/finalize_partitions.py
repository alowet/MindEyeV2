"""
Step 2b: Finalize partitioned activations.

After distributed activation extraction completes across multiple GPUs,
this script merges the partition metadata into a unified dataset metadata.
"""

import logging
from pathlib import Path
import yaml

from goodfire_core.storage import finalize_partitions

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    base_dir = Path(config['base_dir'])

    logger.info("=" * 60)
    logger.info("STEP 2b: Finalize Partitioned Activations")
    logger.info("=" * 60)

    # Get dataset directory
    dataset_dir = base_dir / config['activation_extraction']['activations_dataset']

    if not dataset_dir.exists():
        logger.error(f"Dataset directory not found: {dataset_dir}")
        return

    logger.info(f"Finalizing activations at {dataset_dir}")

    try:
        finalize_partitions(str(dataset_dir), metadata_filename="dataset.json")
        logger.info("Successfully finalized partitions")
    except Exception as e:
        logger.error(f"Error finalizing partitions: {e}")
        raise

    logger.info("")
    logger.info("All partitions finalized successfully!")
    logger.info("Ready for training.")


if __name__ == "__main__":
    main()
