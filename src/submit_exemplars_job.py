"""Submit exemplar extraction workers and merge step via Slurm."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_logs_dir(run_dir: Path) -> Path:
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir


def _submit_sbatch(script_path: Path, extra_args: list[str] | None = None) -> str:
    cmd = ["sbatch"]
    if extra_args:
        cmd.extend(extra_args)
    cmd.append(str(script_path))
    completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
    match = re.search(r"Submitted batch job (\d+)", completed.stdout)
    if not match:
        raise RuntimeError(f"Could not parse sbatch output: {completed.stdout}")
    return match.group(1)


def submit(config_path: Path, *, partition: str, cpus: int, mem: str, time_limit: str) -> None:
    from goodfire_core.autointerp.exemplars import pipeline

    config = pipeline.load_config(config_path)
    run_cfg = config["run"]
    output_cfg = config["output"]
    num_workers = int(run_cfg["num_workers"])
    run_dir = Path(output_cfg["run_dir"]).expanduser().resolve()
    logs_dir = _ensure_logs_dir(run_dir)

    python_bin = REPO_ROOT / ".." / "goodfire-core" / ".venv" / "bin" / "python"

    worker_lines = [
        "#!/bin/bash",
        "#SBATCH --job-name=exemplar-workers",
        f"#SBATCH --output={logs_dir}/%x-%A_%a.out",
        f"#SBATCH --error={logs_dir}/%x-%A_%a.err",
        f"#SBATCH --array=0-{num_workers - 1}",
        f"#SBATCH --time={time_limit}",
        f"#SBATCH --cpus-per-task={cpus}",
        f"#SBATCH --mem={mem}",
        "#SBATCH --ntasks=1",
        "#SBATCH --gpus-per-task=1",
        f"#SBATCH --partition={partition}",
        f"#SBATCH --chdir={os.getcwd()}",
        "",
        f"export CONFIG_PATH={config_path}",
        "export WORKER_ID=${SLURM_ARRAY_TASK_ID}",
        "",
        f"{python_bin} - <<'PY'",
        "import os",
        "from pathlib import Path",
        "import torch",
        "",
        "from goodfire_core.autointerp.exemplars import pipeline",
        "",
        'config = pipeline.load_config(Path(os.environ["CONFIG_PATH"]))',
        'worker_id = int(os.environ["WORKER_ID"])',
        'with torch.autocast(device_type="cuda", dtype=torch.float16):',
        "\tmetadata = pipeline.run_worker(config, worker_id=worker_id)",
        "print(metadata)",
        "PY",
    ]
    worker_script = "\n".join(worker_lines) + "\n"

    worker_script_path = logs_dir / "submit_workers.sbatch"
    worker_script_path.write_text(worker_script)
    worker_script_path.chmod(0o750)

    merge_lines = [
        "#!/bin/bash",
        "#SBATCH --job-name=exemplar-merge",
        f"#SBATCH --output={logs_dir}/%x-%j.out",
        f"#SBATCH --error={logs_dir}/%x-%j.err",
        "#SBATCH --time=01:00:00",
        "#SBATCH --cpus-per-task=4",
        "#SBATCH --mem=16G",
        f"#SBATCH --partition={partition}",
        f"#SBATCH --chdir={os.getcwd()}",
        "",
        f"{python_bin} - <<'PY'",
        "from goodfire_core.autointerp.exemplars import merge",
        f'merge.merge_run("{run_dir}")',
        "PY",
    ]
    merge_script = "\n".join(merge_lines) + "\n"

    merge_script_path = logs_dir / "submit_merge.sbatch"
    merge_script_path.write_text(merge_script)
    merge_script_path.chmod(0o750)

    worker_job_id = _submit_sbatch(worker_script_path)
    _submit_sbatch(merge_script_path, [f"--dependency=afterok:{worker_job_id}"])

    print(f"Worker job {worker_job_id} submitted; merge job queued with afterok dependency.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Submit exemplar extraction jobs with automatic merge"
    )
    parser.add_argument("config", type=Path, help="Path to exemplar pipeline YAML config")
    parser.add_argument("--partition", default="h200-dev", help="Slurm partition")
    parser.add_argument("--cpus", type=int, default=6, help="CPUs per task")
    parser.add_argument("--mem", default="16G", help="Memory per task (Slurm format)")
    parser.add_argument("--time", default="24:00:00", help="Wall time for worker array (HH:MM:SS)")
    args = parser.parse_args()

    submit(
        args.config.resolve(),
        partition=args.partition,
        cpus=args.cpus,
        mem=args.mem,
        time_limit=args.time,
    )


if __name__ == "__main__":
    main()
