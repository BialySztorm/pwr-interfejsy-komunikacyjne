"""Sample and anonymize texts from dataset.csv for a blind human rating session.

Picks a random subset of texts (excluding one or more speakers, e.g. the person
running the benchmark, to keep their own ratings unbiased), assigns each a random
id that reveals nothing about who wrote it or what its filename-derived reference
label is, and writes two files:

  - results/rating_sheet-NNN.csv: anon_id, text, and empty sentiment/emotion/rater
    columns -- give this to human raters. The text itself IS shown (raters need to
    read it to judge it); what's hidden is the speaker and the reference label.
  - results/mapping-NNN.csv (gitignored, never hand this to raters): anon_id -> the
    real id, speaker, and reference labels, so ratings can be scored later without
    priming raters with the "answer key" beforehand.

Run aggregate_ratings.py (once it exists) on a filled-in rating_sheet-NNN.csv to
compare human ratings against the reference and against the models.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def next_run_number(results_dir: Path) -> int:
    pattern = re.compile(r"^mapping-(\d{3})\.csv$")
    existing = [
        int(match.group(1))
        for path in results_dir.glob("mapping-*.csv")
        if (match := pattern.match(path.name))
    ]
    return max(existing, default=0) + 1


def load_dataset(dataset_path: Path) -> list[dict]:
    with dataset_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample and anonymize texts from dataset.csv for human rating."
    )
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "data" / "dataset.csv")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--n", type=int, default=30, help="Number of texts to sample (default: 30).")
    parser.add_argument(
        "--exclude-speaker",
        action="append",
        default=[],
        metavar="NAME",
        help="Speaker to exclude from sampling (repeatable, e.g. the person doing the rating).",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Random seed, for a reproducible sample."
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.seed is not None:
        random.seed(args.seed)

    if not args.dataset.exists():
        print(f"Dataset not found: {args.dataset}. Run build_dataset.py first.", file=sys.stderr)
        return 1

    rows = load_dataset(args.dataset)
    excluded = set(args.exclude_speaker)
    pool = [row for row in rows if row["speaker"] not in excluded]

    if len(pool) < args.n:
        print(
            f"Only {len(pool)} texts available after excluding {sorted(excluded) or 'nobody'}, "
            f"fewer than the requested {args.n}. Sampling all of them.",
            file=sys.stderr,
        )
    sample = random.sample(pool, min(args.n, len(pool)))

    args.results_dir.mkdir(parents=True, exist_ok=True)
    run_suffix = f"{next_run_number(args.results_dir):03d}"
    mapping_path = args.results_dir / f"mapping-{run_suffix}.csv"
    sheet_path = args.results_dir / f"rating_sheet-{run_suffix}.csv"

    used_ids: set[str] = set()
    anon_rows = []
    for row in sample:
        anon_id = uuid.uuid4().hex[:8]
        while anon_id in used_ids:
            anon_id = uuid.uuid4().hex[:8]
        used_ids.add(anon_id)
        anon_rows.append({"anon_id": anon_id, **row})

    random.shuffle(anon_rows)

    with mapping_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["anon_id", "id", "speaker", "ref_sentiment", "ref_emotion"]
        )
        writer.writeheader()
        for row in anon_rows:
            writer.writerow(
                {
                    "anon_id": row["anon_id"],
                    "id": row["id"],
                    "speaker": row["speaker"],
                    "ref_sentiment": row["ref_sentiment"],
                    "ref_emotion": row["ref_emotion"],
                }
            )

    with sheet_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["anon_id", "text", "sentiment", "emotion", "rater"]
        )
        writer.writeheader()
        for row in anon_rows:
            writer.writerow({"anon_id": row["anon_id"], "text": row["text"]})

    print(f"Sampled {len(anon_rows)} texts (excluded: {sorted(excluded) or 'nobody'}).")
    print(f"Rating sheet (hand this to raters): {sheet_path}")
    print(f"Mapping (keep private from raters!): {mapping_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
