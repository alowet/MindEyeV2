from __future__ import annotations

import base64
from collections.abc import Hashable
from io import BytesIO
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from openai.types.chat import ChatCompletionMessageParam
from PIL import Image  # pyright: ignore[reportMissingImports, reportAttributeAccessIssue]

from goodfire_core.autointerp import PromptBuilder, PromptBuilderPayload

PROMPT = """You are given several images from a Natural Scenes Dataset. Each image is 224x224 pixels and share a specific feature (they are all maximally activating examples for a specific feature from an AI model trained on fMRI embeddings of subjects viewing the same set of images).

You are also given a \"feature visualization\" image that emphasizes the activation of this feature on a synthetically generated image.

Your job is to assign a single concise label (≤20 words) for this feature. Your label should capture the most salient, consistent characteristic present in all images.

Goal: Prefer the most specific, relevant concept common to all images.

How to decide:
1) Identify the intersection, not the union. Ignore elements seen in only 1 image.
2) Do not make up a label; if you cannot see any pattern whatsoever, return \"Uninterpretable\".

Calibration for \"confidence\" (0-1):
- 0.90–1.00: unmistakable and **highly specific** feature present in all images.
- 0.60–0.89: clear high-level concept, but subtype/detail uncertain.
- 0.30–0.59: weak/ambiguous commonality or possible confounding artifact.
- <0.30: minimal evidence of a shared feature.

CRITICAL: You MUST respond with ONLY a valid JSON object. No explanations, no markdown, no additional text.
Required JSON format:
{
    \"label\": \"your label here\",
    \"confidence\": 0.85
}

Rules:
1. Return ONLY the JSON object above
2. No markdown code blocks
3. No explanations or additional text
4. Confidence must be a number between 0 and 1
5. Use double quotes for all strings
6. No trailing commas

Example valid response:
{\"label\": \"label text goes here\", \"confidence\": 0.7}
"""


class DigipathPromptBuilder(PromptBuilder):
    """Base class for an example prompt builder that includes exemplar images and feature visualizations."""

    def __init__(
        self,
        *,
        prompt_text: str = PROMPT,
        exemplar_parquet: str
        | Path = "/mnt/polished-lake/home/alowet/MindEyeV2/src/max_act_run/feature_exemplars.parquet",
        image_dir: str | Path = "/mnt/polished-lake/data/digipath/tcga_rgb_patches",
        exemplar_columns: list[str] | None = None,
        feature_viz_root: str
        | Path = "/mnt/polished-lake/home/alowet/MindEyeV2/src/coco_images_224_float16.hdf5",
        feature_viz_subdir: str = "feature_viz_strength_1",
        max_exemplars_per_feature: int = 3,
    ) -> None:
        cleaned_prompt = str(prompt_text).strip()
        if not cleaned_prompt:
            raise ValueError("prompt_text must be a non-empty string")
        self._prompt_text = cleaned_prompt
        self._columns = exemplar_columns or [
            "feature_id",
            "rank",
            "sequence_id",
            "token_pos",
            "exemplar_kind",
        ]
        self._max_exemplars_per_feature = max(1, int(max_exemplars_per_feature))
        self._cached_df: pd.DataFrame | None = None
        self._cached_source: Path | None = None
        self._exemplar_path = Path(exemplar_parquet)
        self._image_dir = Path(image_dir)
        self._feature_viz_dir = Path(feature_viz_root) / feature_viz_subdir

    def __call__(self, feature_id: int) -> PromptBuilderPayload:
        exemplar_content, exemplar_metadata = self._build_exemplar_content(feature_id)

        viz_b64, viz_path = self._load_feature_viz(feature_id)

        message_content: list[dict[str, Any]] = [{"type": "text", "text": self._prompt_text}]
        message_content.extend(exemplar_content)
        message_content.append({"type": "text", "text": "Feature visualization image:"})
        message_content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{viz_b64}",
                },
            }
        )

        metadata: dict[str, Any] = {"feature_viz_path": str(viz_path)}
        if exemplar_metadata:
            metadata.update(exemplar_metadata)
        metadata.setdefault("num_exemplars_used", 0)

        messages: list[ChatCompletionMessageParam] = cast(
            list[ChatCompletionMessageParam],
            [
                {
                    "role": "user",
                    "content": message_content,
                }
            ],
        )

        return PromptBuilderPayload(
            messages=messages,
            metadata=metadata,
            model_kwargs={"response_format": {"type": "json_object"}},
        )

    @property
    def prompt_text(self) -> str:
        """Return the text block used to anchor the labeling prompt."""
        return self._prompt_text

    def _get_exemplar_index(self) -> pd.DataFrame:
        if self._cached_df is None or self._cached_source != self._exemplar_path:
            df = pd.read_parquet(self._exemplar_path, columns=self._columns)
            if "feature_id" not in df.columns:
                raise ValueError(
                    f"Exemplar parquet at {self._exemplar_path} missing required 'feature_id' column"
                )
            self._cached_df = df.set_index("feature_id")
            self._cached_source = self._exemplar_path
        return self._cached_df

    def _load_feature_viz(self, feature_id: int) -> tuple[str, Path]:
        filename = f"{feature_id:05d}.jpg"
        viz_path = self._feature_viz_dir / filename
        if not viz_path.exists():
            raise ValueError(
                f"Feature visualization not found for feature {feature_id} at {viz_path}"
            )

        with Image.open(viz_path) as image:
            buffer = BytesIO()
            image.save(buffer, format="JPEG")
        return base64.b64encode(buffer.getvalue()).decode(), viz_path

    def _select_exemplars(self, feature_id: int, max_exemplars: int) -> list[pd.Series]:
        exemplar_index = self._get_exemplar_index()

        if feature_id not in exemplar_index.index:
            raise ValueError(
                f"Feature {feature_id} not found in exemplars at {self._exemplar_path}"
            )

        rows = exemplar_index.loc[feature_id]
        if isinstance(rows, pd.Series):
            rows = rows.to_frame().T

        rows = rows.sort_values(by="rank")
        rows = rows[rows["exemplar_kind"] == "max"]

        selected_rows: list[pd.Series] = []
        used_sequence_ids: set[str] = set()
        seen_row_indices: set[Hashable] = set()

        for _, row in rows.iterrows():
            sequence_id = str(row.sequence_id)
            if sequence_id in used_sequence_ids:
                continue
            selected_rows.append(row)
            used_sequence_ids.add(sequence_id)
            seen_row_indices.add(row.name)
            if len(selected_rows) >= max_exemplars:
                break

        if len(selected_rows) < max_exemplars:
            for _, row in rows.iterrows():
                if len(selected_rows) >= max_exemplars:
                    break
                row_index = row.name
                if row_index in seen_row_indices:
                    continue
                selected_rows.append(row)
                seen_row_indices.add(row_index)

        return selected_rows

    def available_feature_ids(self) -> list[int]:
        """Return all feature IDs present in the exemplar index."""
        exemplar_index = self._get_exemplar_index()
        unique_ids = sorted(exemplar_index.index.unique().tolist())
        return [int(feature_id) for feature_id in unique_ids]

    def _build_exemplar_content(
        self,
        feature_id: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        selected_rows = self._select_exemplars(feature_id, self._max_exemplars_per_feature)

        message_entries: list[dict[str, Any]] = []
        image_paths: list[dict[str, Any]] = []
        skipped: list[str] = []

        for row in selected_rows:
            numpy_path = self._image_dir / f"{row.sequence_id}_rgb.npy"
            try:
                patch = np.load(numpy_path, mmap_mode="r")[int(row.token_pos)]
                patch_pil = Image.fromarray(patch)
                buffered = BytesIO()
                patch_pil.save(buffered, format="PNG")
                encoded_image = base64.b64encode(buffered.getvalue()).decode()
                message_entries.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{encoded_image}",
                        },
                    }
                )
                image_paths.append(
                    {
                        "image_path": str(numpy_path),
                        "token_pos": int(row.token_pos),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                skipped.append(f"{numpy_path}:{row.token_pos} -> {exc}")

        metadata: dict[str, Any] = {}
        if image_paths:
            metadata["image_paths"] = image_paths
            metadata["num_exemplars_used"] = len(image_paths)
        else:
            metadata["num_exemplars_used"] = 0
        if skipped:
            metadata["skipped_exemplars"] = skipped

        return message_entries, metadata
