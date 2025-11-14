from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from image_detection_metric import ImageDetectionEvalMetric
from openai import OpenAI

from goodfire_core.autointerp.evaluation.detection import DetectionEvalMetric
from goodfire_core.autointerp.evaluation.label_evaluation import (
    LabelEvaluator,
    LabelMetricOutput,
    LabelSet,
)

# Load environment variables from .env file before using any providers
load_dotenv()

DEFAULT_CONFIG_PATH = Path("judge_trials_config.json")


@dataclass
class JudgeConfig:
    labels_dir: Path
    exemplar_path: Path
    image_dir: Path
    output: Path
    provider: str
    model: str
    trials: int = 5
    distractors: int = 5
    top_k: int = 10
    metadata_output: Path | None = None
    features: list[int] | None = None

    @classmethod
    def from_mapping(cls, data: dict) -> JudgeConfig:
        return cls(
            labels_dir=Path(data["labels_dir"]),
            exemplar_path=Path(data["exemplar_path"]),
            image_dir=Path(data["image_dir"]),
            output=Path(data.get("output", "judge_trials.jsonl")),
            provider=_normalise_provider(data.get("provider", "openrouter")),
            model=data.get("model", "anthropic/claude-sonnet-4"),
            trials=int(data.get("trials", 5)),
            distractors=int(data.get("distractors", 5)),
            top_k=int(data.get("top_k", 10)),
            metadata_output=Path(data["metadata_output"]) if data.get("metadata_output") else None,
            features=[int(fid) for fid in data.get("features", [])] or None,
        )

    def to_dict(self) -> dict:
        return {
            "labels_dir": str(self.labels_dir),
            "exemplar_path": str(self.exemplar_path),
            "image_dir": str(self.image_dir),
            "output": str(self.output),
            "provider": self.provider,
            "model": self.model,
            "trials": self.trials,
            "distractors": self.distractors,
            "top_k": self.top_k,
            "metadata_output": None if self.metadata_output is None else str(self.metadata_output),
            "features": None if self.features is None else self.features,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run detection judge trials for histology images")
    parser.add_argument("config", type=Path, nargs="?", help="Path to JSON config file")
    parser.add_argument("labels_dir", type=Path, nargs="?")
    parser.add_argument("--features", type=int, nargs="*", help="Feature IDs to evaluate")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--distractors", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--provider", choices=["openrouter", "openai"], help="LLM provider")
    parser.add_argument("--model", type=str)
    parser.add_argument("--exemplar-path", type=Path)
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metadata-output", type=Path)
    parser.add_argument(
        "--write-config", type=Path, help="Optional path to dump the effective config as JSON"
    )
    return parser.parse_args()


PROVIDER_CHOICES = ("openrouter", "openai")


def _normalise_provider(value: str | None) -> str:
    if value is None:
        return "openrouter"
    lowered = value.strip().lower()

    if lowered not in PROVIDER_CHOICES:
        available = ", ".join(PROVIDER_CHOICES)
        raise ValueError(f"Unsupported provider '{value}'. Choose from: {available}")
    return lowered


def load_config_from_file(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config file {path} not found")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def merge_args_with_config(args: argparse.Namespace) -> JudgeConfig:
    base_config: dict

    config_path = args.config
    if config_path is None and args.labels_dir is None:
        if DEFAULT_CONFIG_PATH.exists():
            config_path = DEFAULT_CONFIG_PATH
        else:
            raise ValueError("Either a config file or labels_dir must be supplied")

    base_config = load_config_from_file(config_path) if config_path else {}

    overrides: dict[str, object] = {}
    if args.labels_dir:
        overrides["labels_dir"] = str(args.labels_dir)
    if args.exemplar_path:
        overrides["exemplar_path"] = str(args.exemplar_path)
    if args.image_dir:
        overrides["image_dir"] = str(args.image_dir)
    if args.output:
        overrides["output"] = str(args.output)
    if args.provider:
        overrides["provider"] = _normalise_provider(args.provider)
    if args.model:
        overrides["model"] = args.model
    if args.trials is not None:
        overrides["trials"] = args.trials
    if args.distractors is not None:
        overrides["distractors"] = args.distractors
    if args.top_k is not None:
        overrides["top_k"] = args.top_k
    if args.metadata_output:
        overrides["metadata_output"] = str(args.metadata_output)
    if args.features:
        overrides["features"] = args.features

    merged = {**base_config, **overrides}
    missing = [key for key in ["labels_dir", "exemplar_path", "image_dir"] if key not in merged]
    if missing:
        raise ValueError(f"Missing required config entries: {missing}")

    return JudgeConfig.from_mapping(merged)


def get_client(provider: str) -> OpenAI:
    """Create an OpenAI client for the given provider, getting API keys from environment."""
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        return OpenAI(api_key=api_key)
    else:  # openrouter
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable not set")
        return OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")


def build_metric(config: JudgeConfig, label_set: LabelSet) -> DetectionEvalMetric:
    client = get_client(config.provider)
    metric = ImageDetectionEvalMetric(
        label_set=label_set,
        provider=config.provider,
        model=config.model,
        client=client,
        exemplar_parquet=config.exemplar_path,
        image_root=config.image_dir,
        top_k=config.top_k,
        n_trials=config.trials,
        num_distractors=config.distractors,
    )
    return metric


def write_logs(metric: DetectionEvalMetric, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for log in metric.logs:
            handle.write(json.dumps(log.to_dict()) + "\n")


def stream_logs(
    evaluator: LabelEvaluator,
    metric: DetectionEvalMetric,
    output_path: Path,
) -> dict[int, list]:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    async def _run_and_stream() -> dict[int, list[LabelMetricOutput]]:
        results: dict[int, list[LabelMetricOutput]] = {}
        handle = output_path.open("w", encoding="utf-8")
        try:
            for metric_instance in evaluator.metrics:
                await metric_instance.setup(evaluator.feature_ids)

            for index, feature_id in enumerate(evaluator.feature_ids, start=1):
                feature_results: list[LabelMetricOutput] = []
                for metric_instance in evaluator.metrics:
                    output = await metric_instance.run(feature_id)
                    feature_results.append(output)

                results[feature_id] = feature_results

                if isinstance(metric, ImageDetectionEvalMetric):
                    for log_entry in metric.logs:
                        handle.write(json.dumps(log_entry.to_dict()) + "\n")
                        handle.flush()
                    metric.logs.clear()

                print(f"Processed feature {feature_id} ({index}/{len(evaluator.feature_ids)})")
        finally:
            for metric_instance in evaluator.metrics:
                await metric_instance.teardown()
            handle.close()

        return results

    return asyncio.run(_run_and_stream())


def write_metadata(config: JudgeConfig, total_features: int, total_logs: int) -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    summary = {
        "timestamp": timestamp,
        "config": config.to_dict(),
        "results": {
            "features_requested": None if config.features is None else len(config.features),
            "features_processed": total_features,
            "trial_logs": total_logs,
        },
    }

    metadata_dir = config.metadata_output or config.labels_dir
    metadata_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = metadata_dir / "judge_trials_metadata.json"
    metadata_path.write_text(json.dumps(summary, indent=2))


def main() -> None:
    args = parse_args()
    config = merge_args_with_config(args)

    label_set = LabelSet.load(config.labels_dir)
    metric = build_metric(config, label_set)

    evaluator = LabelEvaluator(
        label_set=label_set,
        metrics=[metric],
        feature_ids=config.features,
        output_dir=config.metadata_output or config.labels_dir,
    )

    if isinstance(metric, ImageDetectionEvalMetric):
        results = stream_logs(evaluator, metric, config.output)
    else:
        results = asyncio.run(evaluator.run())
        write_logs(metric, config.output)

    total_logs = sum(len(v) for v in results.values())
    write_metadata(config, total_features=len(results), total_logs=total_logs)

    if args.write_config:
        args.write_config.write_text(json.dumps(config.to_dict(), indent=2))

    print(f"Wrote {total_logs} trial logs to {config.output}")


if __name__ == "__main__":
    main()
