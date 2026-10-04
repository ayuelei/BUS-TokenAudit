from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.public_cleanup import compare_public_cleanup


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify cleanup against an archived export without running inference.")
    parser.add_argument("--before", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(compare_public_cleanup(args.before.resolve(), root), indent=2))


if __name__ == "__main__":
    main()
