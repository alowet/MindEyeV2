from __future__ import annotations

import asyncio
import base64
from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image  # pyright: ignore[reportMissingImports, reportAttributeAccessIssue]

from goodfire_core.autointerp.evaluation.detection import DetectionEvalMetric, TrialChoice


@dataclass
class ImageChoiceMeta:
    source_path: str


class ImageDetectionEvalMetric(DetectionEvalMetric):
    def __init__(
        self,
        *,
        label_set,
        provider: str,
        model: str,
        client,
        exemplar_parquet: Path,
        image_root: Path,
        top_k: int = 10,
        num_distractors: int = 5,
        n_trials: int = 3,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            label_set=label_set,
            provider=provider,
            model=model,
            client=client,
            num_distractors=num_distractors,
            n_trials=n_trials,
            seed=seed,
        )
        self.exemplar_parquet = Path(exemplar_parquet)
        self.image_root = Path(image_root)
        self.top_k = top_k
        self.config.update(
            {
                "exemplar_parquet": str(self.exemplar_parquet),
                "image_root": str(self.image_root),
                "top_k": top_k,
            }
        )

        self._exemplar_df: pd.DataFrame | None = None
        self._feature_ids: list[int] | None = None

    async def setup(self, feature_ids):
        if self._exemplar_df is None:
            df = await asyncio.to_thread(pd.read_parquet, self.exemplar_parquet)
            if "feature_id" not in df.columns:
                raise ValueError("exemplar parquet missing 'feature_id' column")
            self._exemplar_df = df.sort_values("rank").set_index("feature_id")
            self._feature_ids = sorted(df["feature_id"].unique())

    async def sample_positive(self, feature_id: int) -> TrialChoice | None:
        rows = self._get_top_rows(feature_id)
        if rows.empty:
            return None
        for record in self._shuffled_records(rows):
            sample = await self._load_image(record)
            if sample is not None:
                payload, metadata = sample
                return TrialChoice(letter="", messages=payload, is_positive=True, metadata=metadata)
        return None

    async def sample_negatives(self, feature_id: int, count: int) -> list[TrialChoice]:
        if not self._feature_ids:
            return []

        negatives: list[TrialChoice] = []
        candidates = [fid for fid in self._feature_ids if fid != feature_id]
        if not candidates:
            return []

        while len(negatives) < count and candidates:
            other_id = self._random.choice(candidates)
            rows = self._get_top_rows(other_id)
            if rows.empty:
                continue
            for record in self._shuffled_records(rows):
                sample = await self._load_image(record)
                if sample is None:
                    continue
                payload, metadata = sample
                negatives.append(
                    TrialChoice(letter="", messages=payload, is_positive=False, metadata=metadata)
                )
                break
        return negatives

    def build_prompt(self, label: str, choices: Sequence[TrialChoice]) -> list[dict[str, Any]]:
        """Build a unified prompt format for all providers."""
        letters = [chr(ord("A") + idx) for idx in range(len(choices))]

        prompt_text = (
            "You are given several patches from H&E-stained histopathology slides, each tagged with a letter."
            "\nEach image is a 112x112 µm patch from a whole-slide image."
            '\n\nYou are also given a text label describing a histologic "feature" that is exemplified by one of the patches and not the others.'
            "\n\nTask: Choose the letter of the patch that best matches the label."
            "\n\nGuidelines:"
            "\n- Break ties by choosing the most specific match to the label."
            f'\n- CRITICAL: Respond ONLY with valid JSON object: {{"choice": <letter>}}. No extra text.'
            f"\n\nFeature label: {label}"
            "\n\nNow compare the following images:"
        )

        # Build content array with text and images
        content = []

        # Add the main prompt text
        content.append({"type": "text", "text": prompt_text})

        # Add each image with its letter
        for letter, choice in zip(letters, choices, strict=False):
            content.append({"type": "text", "text": f"\n\nImage {letter}:"})
            # Assume the first message in choices is the image
            for message in choice.messages:
                if message.get("type") == "input_image":
                    # Convert to standard image format
                    image_url = message.get("image_url")
                    content.append({"type": "image_url", "image_url": {"url": image_url}})

        # Add final instruction
        content.append(
            {
                "type": "text",
                "text": '\n\nProvide your JSON answer now. ONLY respond with valid JSON object: {"choice": <letter>}. No extra text, no formatting or backticks, just the JSON object.',
            }
        )

        # Return as a single user message
        return [{"role": "user", "content": content}]

    def _get_top_rows(self, feature_id: int) -> pd.DataFrame:
        if self._exemplar_df is None:
            return pd.DataFrame()
        try:
            rows = self._exemplar_df.loc[[feature_id]].copy()
        except KeyError:
            return pd.DataFrame()
        rows = rows.sort_values("rank")
        rows = rows[rows["exemplar_kind"] == "max"]
        return rows.head(self.top_k)

    def _shuffled_records(self, rows: pd.DataFrame):
        records = rows.to_dict("records")
        self._random.shuffle(records)
        return records

    async def _load_image(
        self, record: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
        image_path = self.image_root / f"{record['sequence_id']}_rgb.npy"
        try:
            array = await asyncio.to_thread(np.load, image_path)
            token_index = int(record["token_pos"])
            patch = array[token_index]
        except Exception:
            return None

        image = Image.fromarray(patch)
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode()

        payload = [
            {
                "type": "input_image",
                "image_url": f"data:image/png;base64,{encoded}",
            }
        ]
        metadata = {
            "source_path": str(image_path),
            "token_pos": int(record.get("token_pos", -1)),
        }
        return payload, metadata
