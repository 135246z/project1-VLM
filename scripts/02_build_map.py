#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from vlm_semantic_mapping.database import save_database
from vlm_semantic_mapping.io_utils import load_config
from vlm_semantic_mapping.pipeline import build_map
from vlm_semantic_mapping.visualize import save_semantic_map_ply


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an object-level semantic map.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = Path(config.get("output_dir", "outputs"))
    objects = build_map(config)
    save_database(output_dir / "object_database.json", objects)
    save_semantic_map_ply(output_dir / "semantic_map.ply", objects)
    print(f"saved {len(objects)} objects to {output_dir / 'object_database.json'}")


if __name__ == "__main__":
    main()

