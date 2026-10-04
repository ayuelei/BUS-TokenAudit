from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Print or execute a recorded paper training recipe.")
    parser.add_argument("--family", choices=("dino", "qwen"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--device")
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs" / f"{args.family}_seed{args.seed}.json").read_text())
    command = [sys.executable, "-m", config["module"]]
    for key, value in config["arguments"].items():
        if key == "device" and args.device:
            value = args.device
        option = "--" + key.replace("_", "-")
        if value is True:
            command.append(option)
        elif value is not None and value is not False:
            command.extend([option, str(value)])
    print(shlex.join(command), flush=True)
    if not args.print_only:
        subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
