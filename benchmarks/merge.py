"""Merge independently timed passes after checking their software and inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ._history import normalize_comparison


def _complete(path: Path) -> dict:
    data = normalize_comparison(json.loads(path.read_text(encoding="utf-8")))
    if data.get("status") != "complete":
        raise ValueError(f"expected a complete PCR comparison at {path}")
    return data


def merge(timing: dict, resources: dict) -> dict:
    timing = normalize_comparison(timing)
    resources = normalize_comparison(resources)
    if timing["environment"] != resources["environment"]:
        raise ValueError("timing and resource environments differ")
    compared = ("src/pcr/", "examples/", "baselines/")

    def source(run):
        return {k: v for k, v in run["source_sha256"].items() if k.startswith(compared)}

    if source(timing) != source(resources):
        raise ValueError("timing and resource method source hashes differ")
    cases = {(row["window"], row["tokens"]): row for row in timing["records"]}
    if len(cases) != len(timing["records"]):
        raise ValueError("timing cases are repeated")
    observed = set()
    for row in resources["records"]:
        key = row["window"], row["tokens"]
        target = cases.get(key)
        if key in observed or target is None or target["token_sha256"] != row["token_sha256"]:
            raise ValueError(f"resource input does not match a unique timing case: {key}")
        if set(row["resources"]) != {"projection", "prefill_all"}:
            raise ValueError(f"resource case lacks a requested scope: {key}")
        if not all(row["accounting"][stage]["arms"] == target["accounting"][stage]["arms"]
                   for stage in row["resources"]):
            raise ValueError(f"resource arithmetic or ownership changed: {key}")
        for stage in row["resources"]:
            target["accounting"][stage] = row["accounting"][stage]
        target["resources"] = row["resources"]
        observed.add(key)
    for key in ("resource_windows", "resource_lengths", "resource_repeats", "resource_seconds"):
        timing["design"][key] = resources["design"][key]
    requested = {(i, size) for i in timing["design"]["resource_windows"]
                 for size in timing["design"]["resource_lengths"]}
    if observed != requested:
        raise ValueError("resource scope declarations differ from completed cases")
    timing["resource_source_sha256"] = resources["source_sha256"]
    return timing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing", type=Path)
    parser.add_argument("resources", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = merge(_complete(args.timing), _complete(args.resources))
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
