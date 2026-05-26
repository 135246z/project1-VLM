#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from vlm_semantic_mapping.database import load_database, query_objects


def main() -> None:
    parser = argparse.ArgumentParser(description="Query object_database.json by text label.")
    parser.add_argument("--database", default="outputs/object_database.json")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    database = load_database(args.database)
    results = query_objects(database, args.query, top_k=args.top_k)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

