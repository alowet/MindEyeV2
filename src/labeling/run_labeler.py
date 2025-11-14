from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv
from prompt_builder import DigipathPromptBuilder

from goodfire_core.autointerp import FeatureLabeler, JsonLabelResponseParser
from goodfire_core.configs.autointerp import LabelingConfig

load_dotenv()

CONFIG_PATH = Path(__file__).with_name("example_labeling_config.json")
EXEMPLAR_PATH = Path(
    "/mnt/polished-lake/home/alowet/MindEyeV2/src/max_act_run/feature_exemplars.parquet"
)
SOURCE_DATA_PATH = Path("/mnt/polished-lake/home/alowet/MindEyeV2/src/coco_images_224_float16.hdf5")


class LabelerProtocol(Protocol):
    def label_features(self) -> str | None: ...


LabelerFactory = Callable[
    [LabelingConfig, DigipathPromptBuilder, JsonLabelResponseParser], LabelerProtocol
]


def _require_key(env_name: str) -> str:
    value = os.getenv(env_name)
    if not value:
        raise RuntimeError(
            f"{env_name} is required but was not found. Set it via the environment or a .env file."
        )
    return value.strip()


def _load_config(config_path: Path = CONFIG_PATH) -> LabelingConfig:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw_data = json.load(handle)
    if not isinstance(raw_data, dict):
        raise ValueError("Labeling config must be a JSON object.")

    llm_block = raw_data.get("llm")
    if not isinstance(llm_block, dict):
        raise ValueError("Labeling config must include an 'llm' object.")

    provider = str(llm_block.get("provider", "openrouter")).lower()
    if provider == "openrouter":
        llm_block.setdefault("openrouter_api_key", _require_key("OPENROUTER_API_KEY"))
    elif provider == "openai":
        llm_block.setdefault("openai_api_key", _require_key("OPENAI_API_KEY"))
    else:
        raise ValueError("provider must be 'openrouter' or 'openai'.")

    config = LabelingConfig(**raw_data)

    if config.output_dir is not None:
        config.output_dir = config.output_dir.expanduser().resolve()
        try:
            os.makedirs(config.output_dir, exist_ok=True)
        except PermissionError as exc:
            raise PermissionError(
                f"Unable to create output directory at {config.output_dir}: {exc}"
            ) from exc

    return config


def _build_prompt_builder(config: LabelingConfig) -> DigipathPromptBuilder:
    return DigipathPromptBuilder(
        exemplar_parquet=EXEMPLAR_PATH,
        image_dir=SOURCE_DATA_PATH,
        max_exemplars_per_feature=config.max_exemplars_per_feature,
    )


def run_labeling(
    *,
    config_path: Path = CONFIG_PATH,
    labeler_factory: LabelerFactory | None = None,
) -> tuple[str | None, LabelingConfig]:
    config = _load_config(config_path)
    prompt_builder = _build_prompt_builder(config)
    response_parser = JsonLabelResponseParser()

    if labeler_factory is None:
        labeler = FeatureLabeler(
            config=config,
            prompt_builder=prompt_builder,
            response_parser=response_parser,
        )
    else:
        labeler = labeler_factory(config, prompt_builder, response_parser)

    result = labeler.label_features()
    return result, config


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Label digipath features with an LLM")
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Path to a JSON config file (defaults to example_labeling_config.json)",
    )
    args = parser.parse_args()

    result, config = run_labeling(config_path=args.config)
    if result:
        print(result)
    elif config.output_dir:
        print(f"Labels saved to {config.output_dir}")
    else:
        print("No labels generated.")


if __name__ == "__main__":
    main()
