"""Tokenize labeled training and evaluation fixtures for the probe benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PROMPT = "Read this movie review and give a one-sentence summary.\nReview: {sentence}\nSummary:"


def main() -> None:
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    manifest = json.loads(
        (args.fixture_dir / "retrieval_manifest.json").read_text(encoding="utf-8")
    )
    metadata = {
        key: manifest[key] for key in ("dataset", "revision", "source_page", "original_paper")
    }
    metadata["prompt_template"] = PROMPT
    metadata["tokenizer_sha256"] = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    splits = {}
    seen = set()
    for split in ("train", "eval"):
        raw = (args.fixture_dir / f"{split}.jsonl").read_bytes()
        records = [json.loads(line) for line in raw.splitlines()]
        text_hashes = {row["normalized_text_sha256"] for row in records}
        if len(text_hashes) != len(records) or seen & text_hashes:
            raise ValueError("the fixtures have duplicate or overlapping texts")
        seen.update(text_hashes)
        prompts = [PROMPT.format(sentence=row["sentence"].strip()) for row in records]
        encoded = tokenizer.encode_batch(prompts, add_special_tokens=False)
        splits[split] = [
            {"ids": tokens.ids, "label": row["label"]}
            for tokens, row in zip(encoded, records, strict=True)
        ]
        metadata[f"{split}_count"] = len(records)
        metadata[f"{split}_fixture_sha256"] = hashlib.sha256(raw).hexdigest()
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump({"metadata": metadata, **splits}, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
