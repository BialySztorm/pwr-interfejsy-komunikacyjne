"""Compare our own human ratings (rating_sheet-NNN.csv) against the reference and models.

De-anonymizes one or more filled-in results/rating_sheet-NNN.csv files using their
shared results/mapping-NNN.csv, then computes:

  - inter-rater agreement among the human raters (percent agreement + Cohen's kappa,
    sentiment and emotion separately)
  - human majority vote per text, and its agreement with the filename-derived reference
  - each already-classified model's agreement with the human majority vote, on the same
    subset of texts (restricted to whichever models have results/<model>/predictions.csv)

Writes results/human_ratings_summary.json and results/human_ratings_summary.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import yaml
from sklearn.metrics import cohen_kappa_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def majority_vote(labels: list[str]) -> tuple[str, bool]:
    """Return (majority label, is_unanimous). Ties broken by first-seen order."""
    counts = Counter(labels)
    top_count = max(counts.values())
    winners = [label for label, count in counts.items() if count == top_count]
    winner = next(label for label in labels if label in winners)
    return winner, top_count == len(labels)


def pairwise_human_agreement(rater_labels: dict[str, dict[str, str]]) -> list[dict]:
    """rater_labels: {rater: {anon_id: label}}. Returns pairwise agreement/kappa."""
    raters = list(rater_labels.keys())
    results = []
    for i in range(len(raters)):
        for j in range(i + 1, len(raters)):
            a, b = raters[i], raters[j]
            shared_ids = sorted(set(rater_labels[a]) & set(rater_labels[b]))
            a_labels = [rater_labels[a][anon_id] for anon_id in shared_ids]
            b_labels = [rater_labels[b][anon_id] for anon_id in shared_ids]
            agreement = sum(1 for x, y in zip(a_labels, b_labels) if x == y) / len(shared_ids)
            kappa = cohen_kappa_score(a_labels, b_labels)
            results.append({"rater_a": a, "rater_b": b, "agreement": agreement, "kappa": kappa})
    return results


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare human ratings against the reference and against models."
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument(
        "--mapping",
        type=Path,
        default=None,
        help="mapping-NNN.csv to use (default: the one matching --rating-sheets' run number).",
    )
    parser.add_argument(
        "--rating-sheets",
        type=Path,
        nargs="+",
        default=None,
        help="Filled-in rating_sheet-NNN.csv files (default: all results/rating_sheet-*.csv).",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)

    sheet_paths = args.rating_sheets or sorted(args.results_dir.glob("rating_sheet-*.csv"))
    if not sheet_paths:
        print(f"No rating_sheet-*.csv found under {args.results_dir}.", file=sys.stderr)
        return 1

    mapping_path = args.mapping or (args.results_dir / "mapping-001.csv")
    if not mapping_path.exists():
        print(f"Mapping file not found: {mapping_path}. Run anonymize_texts.py first.", file=sys.stderr)
        return 1
    mapping = {row["anon_id"]: row for row in load_csv(mapping_path)}

    sentiment_by_rater: dict[str, dict[str, str]] = {}
    emotion_by_rater: dict[str, dict[str, str]] = {}
    for sheet_path in sheet_paths:
        rows = load_csv(sheet_path)
        rater = next((row["rater"] for row in rows if row.get("rater")), sheet_path.stem)
        sentiment_by_rater[rater] = {row["anon_id"]: row["sentiment"] for row in rows}
        emotion_by_rater[rater] = {row["anon_id"]: row["emotion"] for row in rows}

    anon_ids = sorted(mapping.keys())
    raters = list(sentiment_by_rater.keys())

    majority_sentiment = {}
    majority_emotion = {}
    unanimous_sentiment_count = 0
    unanimous_emotion_count = 0
    for anon_id in anon_ids:
        s_labels = [sentiment_by_rater[r][anon_id] for r in raters if anon_id in sentiment_by_rater[r]]
        e_labels = [emotion_by_rater[r][anon_id] for r in raters if anon_id in emotion_by_rater[r]]
        s_majority, s_unanimous = majority_vote(s_labels)
        e_majority, e_unanimous = majority_vote(e_labels)
        majority_sentiment[anon_id] = s_majority
        majority_emotion[anon_id] = e_majority
        unanimous_sentiment_count += s_unanimous
        unanimous_emotion_count += e_unanimous

    inter_rater_sentiment = pairwise_human_agreement(sentiment_by_rater)
    inter_rater_emotion = pairwise_human_agreement(emotion_by_rater)

    ref_sentiment = [mapping[anon_id]["ref_sentiment"] for anon_id in anon_ids]
    ref_emotion = [mapping[anon_id]["ref_emotion"] for anon_id in anon_ids]
    maj_sentiment_list = [majority_sentiment[anon_id] for anon_id in anon_ids]
    maj_emotion_list = [majority_emotion[anon_id] for anon_id in anon_ids]

    humans_vs_reference = {
        "sentiment": {
            "agreement": sum(1 for a, b in zip(ref_sentiment, maj_sentiment_list) if a == b)
            / len(anon_ids),
            "kappa": cohen_kappa_score(ref_sentiment, maj_sentiment_list),
            "unanimous_pct": unanimous_sentiment_count / len(anon_ids),
        },
        "emotion": {
            "agreement": sum(1 for a, b in zip(ref_emotion, maj_emotion_list) if a == b)
            / len(anon_ids),
            "kappa": cohen_kappa_score(ref_emotion, maj_emotion_list),
            "unanimous_pct": unanimous_emotion_count / len(anon_ids),
        },
    }

    # id (in dataset.csv) -> anon_id, so model predictions (keyed by dataset id) can be
    # looked up against the human majority vote (keyed by anon_id).
    id_to_anon = {row["id"]: anon_id for anon_id, row in mapping.items()}

    models_vs_humans = {}
    for model_name, model_cfg in cfg["models"].items():
        predictions_path = args.results_dir / model_name / "predictions.csv"
        if not predictions_path.exists():
            continue
        predictions = {row["id"]: row["mapped_label"] for row in load_csv(predictions_path)}
        task = model_cfg["task"]
        field_majority = majority_sentiment if task == "sentiment" else majority_emotion
        ref_field = ref_sentiment if task == "sentiment" else ref_emotion

        model_preds, human_majority_subset, ref_subset = [], [], []
        for dataset_id, anon_id in id_to_anon.items():
            if dataset_id not in predictions:
                continue
            model_preds.append(predictions[dataset_id])
            human_majority_subset.append(field_majority[anon_id])
            ref_subset.append(mapping[anon_id][f"ref_{task}"])

        if not model_preds:
            continue
        agreement_vs_humans = sum(
            1 for a, b in zip(model_preds, human_majority_subset) if a == b
        ) / len(model_preds)
        kappa_vs_humans = cohen_kappa_score(model_preds, human_majority_subset)
        agreement_vs_ref_subset = sum(1 for a, b in zip(model_preds, ref_subset) if a == b) / len(
            model_preds
        )

        models_vs_humans[model_name] = {
            "task": task,
            "n": len(model_preds),
            "agreement_vs_human_majority": agreement_vs_humans,
            "kappa_vs_human_majority": kappa_vs_humans,
            "agreement_vs_reference_on_subset": agreement_vs_ref_subset,
        }

    summary = {
        "n_texts": len(anon_ids),
        "raters": raters,
        "inter_rater_agreement": {"sentiment": inter_rater_sentiment, "emotion": inter_rater_emotion},
        "humans_vs_reference": humans_vs_reference,
        "models_vs_human_majority": models_vs_humans,
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "human_ratings_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = ["# Human ratings vs. reference and models", ""]
    lines.append(f"Raters: {', '.join(raters)}. Texts rated: {len(anon_ids)}.")
    lines.append("")
    lines.append("## Inter-rater agreement (sentiment)")
    lines.append("")
    lines.append("| Rater A | Rater B | Agreement | Kappa |")
    lines.append("|---|---|---|---|")
    for pair in inter_rater_sentiment:
        lines.append(
            f"| {pair['rater_a']} | {pair['rater_b']} | {pair['agreement']:.3f} | {pair['kappa']:.3f} |"
        )
    lines.append("")
    lines.append("## Inter-rater agreement (emotion)")
    lines.append("")
    lines.append("| Rater A | Rater B | Agreement | Kappa |")
    lines.append("|---|---|---|---|")
    for pair in inter_rater_emotion:
        lines.append(
            f"| {pair['rater_a']} | {pair['rater_b']} | {pair['agreement']:.3f} | {pair['kappa']:.3f} |"
        )
    lines.append("")
    lines.append("## Human majority vote vs. reference")
    lines.append("")
    lines.append("| Task | Agreement | Kappa | Unanimous |")
    lines.append("|---|---|---|---|")
    for task, stats in humans_vs_reference.items():
        lines.append(
            f"| {task} | {stats['agreement']:.3f} | {stats['kappa']:.3f} | {stats['unanimous_pct']:.1%} |"
        )
    lines.append("")
    lines.append("## Models vs. human majority (same text subset)")
    lines.append("")
    lines.append("| Model | Task | n | Agreement w/ humans | Kappa w/ humans | Agreement w/ reference |")
    lines.append("|---|---|---|---|---|---|")
    for model_name, stats in models_vs_humans.items():
        lines.append(
            f"| {model_name} | {stats['task']} | {stats['n']} | "
            f"{stats['agreement_vs_human_majority']:.3f} | {stats['kappa_vs_human_majority']:.3f} | "
            f"{stats['agreement_vs_reference_on_subset']:.3f} |"
        )
    (args.results_dir / "human_ratings_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {args.results_dir / 'human_ratings_summary.json'}")
    print(f"Wrote {args.results_dir / 'human_ratings_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
