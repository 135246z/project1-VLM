#!/usr/bin/env python3
from __future__ import annotations

import argparse

from vlm_semantic_mapping.io_utils import load_config
from vlm_semantic_mapping.pipeline import run_detection


def main() -> None:
    parser = argparse.ArgumentParser(description="Run open-vocabulary detection and segmentation.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--backend", choices=["precomputed", "langsam"], default=None)
    parser.add_argument("--prompt", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.backend:
        config.setdefault("detection", {})["backend"] = args.backend
    if args.prompt:
        config["prompt"] = args.prompt
    run_detection(config)


if __name__ == "__main__":
    main()

