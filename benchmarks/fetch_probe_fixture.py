"""Retrieve a pinned SST-2 subset for a small auxiliary sentiment probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow.parquet as pq

REVISION = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"
DATASET = "stanfordnlp/sst2"
DOMAIN = b"pcr-sst2-linear-probe-v1\0seed=17\0"
PROMPT = "Classify the sentiment of this movie review as negative or positive.\nReview: {sentence}\nSentiment:"


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def retrieve(url, target, limit=8_000_000):
    request = urllib.request.Request(url, headers={"User-Agent": "PCR-data-fixture/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("download exceeds the expected small-fixture size")
        resolved = urlsplit(response.geturl())
        entry = {
            "requested_url": url,
            "redirect_host": resolved.netloc,
            "redirect_path": resolved.path,
            "bytes": len(raw),
            "sha256": sha256(raw),
            "http_etag": response.headers.get("ETag"),
            "http_last_modified": response.headers.get("Last-Modified"),
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        }
    if target.exists() and target.read_bytes() != raw:
        raise ValueError(f"refusing to overwrite different existing source: {target}")
    target.write_bytes(raw)
    return entry


def prepare(root):
    started = datetime.now(timezone.utc).isoformat()
    root.mkdir(parents=True, exist_ok=True)
    api = f"https://huggingface.co/api/datasets/{DATASET}/revision/{REVISION}"
    sources = {"dataset_api": retrieve(api, root / "source_api.json", 1_000_000)}
    metadata = json.loads((root / "source_api.json").read_text(encoding="utf-8"))
    if metadata["id"] != DATASET or metadata["sha"] != REVISION:
        raise ValueError("upstream dataset revision differs from the fixed plan")
    prefix = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/"
    sources["dataset_card"] = retrieve(prefix + "README.md", root / "source_card.md", 1_000_000)
    raw_splits = {}
    for split in ("train", "validation"):
        filename = f"data/{split}-00000-of-00001.parquet"
        local_name = f"source_{split}.parquet"
        sources[split] = retrieve(prefix + filename, root / local_name)
        raw_splits[split] = pq.read_table(root / local_name).to_pylist()
    if {key: len(value) for key, value in raw_splits.items()} != {
        "train": 67349,
        "validation": 872,
    }:
        raise ValueError("unexpected SST-2 source counts")
    for rows in raw_splits.values():
        if any(not isinstance(row["sentence"], str) or row["label"] not in (0, 1) for row in rows):
            raise ValueError("unexpected labelled-source schema")

    # These rules are fixed before model execution or probe fitting.
    all_labels = defaultdict(set)
    for rows in raw_splits.values():
        for row in rows:
            all_labels[normalized(row["sentence"])].add(row["label"])
    conflicting = {key for key, labels in all_labels.items() if len(labels) != 1}
    validation_texts = {normalized(row["sentence"]) for row in raw_splits["validation"]}
    selected, pool_counts = {}, {}
    for split, each_class in (("train", 128), ("validation", 64)):
        by_text = {}
        rejected = Counter()
        for row in sorted(raw_splits[split], key=lambda value: value["idx"]):
            text = normalized(row["sentence"])
            if not 6 <= len(text.split()) <= 40:
                rejected["outside_6_to_40_whitespace_words"] += 1
                continue
            if text in conflicting:
                rejected["conflicting_normalized_text_label"] += 1
                continue
            if split == "train" and text in validation_texts:
                rejected["normalized_text_in_full_validation_split"] += 1
                continue
            if text in by_text:
                rejected["within_split_normalized_duplicate"] += 1
                continue
            by_text[text] = row
        candidates = []
        for text, row in by_text.items():
            label = int(row["label"])
            key = sha256(
                DOMAIN + split.encode() + b"\0" + str(label).encode() + b"\0" + text.encode()
            )
            candidates.append(
                {
                    "id": f"sst2/{split}/{row['idx']}",
                    "source_split": split,
                    "source_idx": int(row["idx"]),
                    "sentence": row["sentence"],
                    "label": label,
                    "label_name": ("negative", "positive")[label],
                    "normalized_text_sha256": sha256(text.encode()),
                    "selection_sha256": key,
                    "prompt": PROMPT.format(sentence=row["sentence"]),
                }
            )
        pool_counts[split] = {
            "source_rows": len(raw_splits[split]),
            "rejected": dict(rejected),
            "eligible_by_label": dict(Counter(row["label"] for row in candidates)),
        }
        chosen = []
        for label in (0, 1):
            eligible = sorted(
                (row for row in candidates if row["label"] == label),
                key=lambda row: row["selection_sha256"],
            )
            if len(eligible) < each_class:
                raise ValueError("not enough eligible rows for the fixed balanced subset")
            chosen.extend(eligible[:each_class])
        selected[split] = sorted(chosen, key=lambda row: row["selection_sha256"])
    train_keys = {row["normalized_text_sha256"] for row in selected["train"]}
    eval_keys = {row["normalized_text_sha256"] for row in selected["validation"]}
    assert not train_keys & eval_keys
    outputs = {}
    for split, name in (("train", "train.jsonl"), ("validation", "eval.jsonl")):
        raw = ("\n".join(canonical(row) for row in selected[split]) + "\n").encode("utf-8")
        target = root / name
        if target.exists() and target.read_bytes() != raw:
            raise ValueError(f"refusing to overwrite different existing fixture: {name}")
        target.write_bytes(raw)
        outputs[split] = {
            "file": name,
            "bytes": len(raw),
            "sha256": sha256(raw),
            "examples": len(selected[split]),
            "counts_by_label": dict(Counter(row["label"] for row in selected[split])),
            "source_indices": [row["source_idx"] for row in selected[split]],
        }
    manifest = {
        "schema": "pcr-sst2-auxiliary-probe-fixture-v1",
        "status": "complete",
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": DATASET,
        "revision": REVISION,
        "source_page": f"https://huggingface.co/datasets/{DATASET}",
        "original_dataset_page": "https://nlp.stanford.edu/sentiment/",
        "original_paper": "https://aclanthology.org/D13-1170/",
        "upstream_license": metadata.get("cardData", {}).get("license", ["unknown"]),
        "sources": sources,
        "outputs": outputs,
        "labels": {"0": "negative", "1": "positive"},
        "selection": {
            "domain_utf8": DOMAIN.decode(),
            "per_class": {"train": 128, "validation": 64},
            "eligible_length": "6..40 whitespace-separated words after normalization",
            "normalization": "Unicode NFKC, casefold, collapse whitespace",
            "deduplication": "keep smallest source idx per normalized text; exclude conflicting labels",
            "train_exclusion": "exclude normalized text occurring anywhere in full official validation",
            "ordering": "ascending selection_sha256; no model-dependent selection",
        },
        "pool_counts": pool_counts,
        "normalized_train_eval_intersection": 0,
        "prompt_template": PROMPT,
        "limitations": [
            "GLUE SST-2 train contains both review sentences and phrases.",
            "Validation is a labelled development split, used here as a fixed held-out evaluation subset; test labels are hidden and unused.",
            "A 384-example auxiliary-probe fixture is not a standard full SST-2 benchmark score.",
        ],
        "preparation_script_sha256": sha256(Path(__file__).read_bytes()),
        "python": sys.version,
    }
    (root / "retrieval_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Prepared {outputs['train']['examples']} train and {outputs['validation']['examples']} evaluation examples"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    prepare(parser.parse_args().output_dir)
