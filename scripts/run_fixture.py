#!/usr/bin/env python3
"""Run one fixture file against a live llama-server, print the Jev-style response."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jevulator.client import LlamaServerClient
from jevulator.engine import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:9931")
    args = parser.parse_args()

    fixture = json.loads(args.fixture.read_text())
    client = LlamaServerClient(args.url)
    result = evaluate(client, fixture["state"], fixture["questions"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
