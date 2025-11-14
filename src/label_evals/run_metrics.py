#!/usr/bin/env python
# pyright: reportMissingImports=false
"""Run confidence and cosine-similarity metrics using the CONCH text encoder."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from conch.open_clip_custom import create_model as _create_model
    from conch.open_clip_custom import get_tokenizer as _get_tokenizer
    from conch.open_clip_custom import tokenize as _tokenize

    create_model: Callable[..., Any] = _create_model
    get_tokenizer: Callable[..., Any] = _get_tokenizer
    tokenize: Callable[..., Any] = _tokenize
else:
    _conch_module = import_module("conch.open_clip_custom")
    create_model = _conch_module.create_model
    get_tokenizer = _conch_module.get_tokenizer
    tokenize = _conch_module.tokenize

from goodfire_core.autointerp import (
    ConfidenceMetric,
    CosineSimilarityMetric,
    LabelEvaluator,
    LabelSet,
)

DEFAULT_MODEL_CONFIG = "conch_ViT-B-16"
DEFAULT_CHECKPOINT = Path(
    "/mnt/polished-lake/data/hf_cache/hub/models--MahmoodLab--CONCH/snapshots/"
    "f9ca9f877171a28ade80228fb195ac5d79003357/pytorch_model.bin"
)


class ConchTextEmbedder:
    """Thin wrapper around the CONCH text encoder with a simple .embed() API."""

    def __init__(
        self,
        *,
        checkpoint_path: Path,
        model_config: str = DEFAULT_MODEL_CONFIG,
        device: str = "auto",
        normalize: bool = True,
    ) -> None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"CONCH checkpoint not found at {checkpoint_path}")

        resolved_device = self._resolve_device(device)
        self.device = torch.device(resolved_device)
        self.normalize = normalize

        self._tokenizer = get_tokenizer()
        self._model = create_model(
            model_config,
            checkpoint_path=str(checkpoint_path),
            device=self.device,
        )
        self._model.eval()
        self._cache: dict[str, np.ndarray] = {}

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    @torch.inference_mode()
    def embed(self, text: str) -> np.ndarray | None:
        if not text:
            return None

        cached = self._cache.get(text)
        if cached is not None:
            return cached.copy()

        self.embed_many([text])
        cached = self._cache.get(text)
        if cached is None:
            return None
        return cached.copy()

    @torch.inference_mode()
    def embed_many(self, texts: Sequence[str], batch_size: int = 16) -> list[np.ndarray | None]:
        outputs: list[np.ndarray | None] = []
        to_compute: list[str] = []

        for text in texts:
            if text and text not in self._cache:
                to_compute.append(text)

        if to_compute:
            tokens = tokenize(self._tokenizer, to_compute).to(self.device)
            for start in range(0, len(to_compute), batch_size):
                end = start + batch_size
                batch_texts = to_compute[start:end]
                batch_tokens = tokens[start:end]
                features = self._model.encode_text(batch_tokens, normalize=self.normalize).to("cpu")
                for label_text, feature in zip(batch_texts, features, strict=False):
                    self._cache[label_text] = feature.numpy().astype(np.float32)

        for text in texts:
            if not text:
                outputs.append(None)
            else:
                cached = self._cache.get(text)
                outputs.append(cached.copy() if cached is not None else None)

        return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate labels with confidence + cosine similarity using CONCH."
    )
    parser.add_argument(
        "labels_dir",
        type=Path,
        help="Directory containing labels.jsonl + metadata.json for the reference run.",
    )
    parser.add_argument(
        "--comparison",
        type=Path,
        action="append",
        required=True,
        help="Comparison label directories (may be provided multiple times).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to the CONCH checkpoint (pytorch_model.bin).",
    )
    parser.add_argument(
        "--model-config",
        type=str,
        default=DEFAULT_MODEL_CONFIG,
        help="Model config name for CONCH (leave as default for ViT-B-16).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device to use (cpu, cuda, or auto).",
    )
    parser.add_argument(
        "--mode",
        choices=["sequential", "pipeline"],
        default="pipeline",
        help="Execution mode for the evaluator.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=6,
        help="Concurrency limit when running in pipeline mode.",
    )
    parser.add_argument(
        "--feature-ids",
        type=int,
        nargs="*",
        help="Optional subset of feature IDs to evaluate.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write metric outputs as JSONL.",
    )
    return parser.parse_args()


def ensure_paths(paths: Iterable[Path]) -> None:
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Expected path does not exist: {path}")


def serialize_results(results: Mapping[int, Sequence]) -> list[dict]:
    records: list[dict] = []
    for feature_id in sorted(results):
        metrics = [asdict(result) for result in results[feature_id]]
        records.append({"feature_id": feature_id, "metrics": metrics})
    return records


def write_jsonl(path: Path, records: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def collect_labels(label_set: LabelSet) -> list[str]:
    labels: list[str] = []
    for feature_id in label_set.feature_ids:
        result = label_set.get(feature_id)
        if result is None:
            continue
        label_text = result.label
        if label_text:
            labels.append(label_text)
    return labels


def main() -> None:
    args = parse_args()

    ensure_paths([args.labels_dir, *args.comparison, args.checkpoint])

    label_set = LabelSet.load(args.labels_dir)
    comparison_sets = [LabelSet.load(path) for path in args.comparison]

    embedder = ConchTextEmbedder(
        checkpoint_path=args.checkpoint,
        model_config=args.model_config,
        device=args.device,
    )

    metrics = [
        ConfidenceMetric(label_set=label_set),
        CosineSimilarityMetric(
            label_set=label_set,
            embedder=embedder,
            comparison_label_sets=comparison_sets,
        ),
    ]

    evaluator = LabelEvaluator(
        label_set=label_set,
        metrics=metrics,
        feature_ids=args.feature_ids,
        mode=args.mode,
        max_concurrency=args.max_concurrency,
        output_dir=args.output.parent if args.output else None,
    )

    results = asyncio.run(evaluator.run())
    for feature_id in sorted(results):
        print(f"feature_id={feature_id}")
        for item in results[feature_id]:
            print(f"  {item.metric_name}: {item.score}")

    if args.output is not None:
        serialized = serialize_results(results)
        write_jsonl(args.output, serialized)
        print(f"Wrote {len(serialized)} records to {args.output}")


if __name__ == "__main__":
    main()
