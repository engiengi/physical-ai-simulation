#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pi05_robustness.config import ROOT, load_yaml
from pi05_robustness.content import failure_stage
from pi05_robustness.run_logging import RunLogger


KEYS = ["source", "model", "task_id", "condition", "state_id"]


def main() -> None:
    p = argparse.ArgumentParser(description="Build a reviewable failure-video manifest")
    p.add_argument("--output", default=str(ROOT / "outputs/content_report"))
    p.add_argument("--reviews", default=str(ROOT / "configs/failure_reviews.yaml"))
    args = p.parse_args()
    output = Path(args.output)
    sources = {
        "object_suite": ROOT / "outputs/object_suite/episodes.csv",
        "layout_ablation": ROOT / "outputs/layout_ablation/episodes.csv",
        "action_steps": ROOT / "outputs/action_steps/episodes.csv",
    }
    rows = []
    for source, path in sources.items():
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame = frame[~frame["success"].astype(bool)].copy()
        frame["source"] = source
        rows.append(frame)
    if not rows:
        raise FileNotFoundError("Run scripts/12_eval_object_suite.py, 13_eval_layout_ablation.py, or 15_eval_action_steps.py first")
    failures = pd.concat(rows, ignore_index=True)
    failures["automatic_failure_stage"] = failures["failure_reason"].map(failure_stage)
    failures["automatic_first_anomaly_step"] = pd.NA
    failures["manual_failure_stage"] = ""
    failures["manual_first_anomaly_step"] = pd.NA
    failures["manual_marker_x"] = pd.NA
    failures["manual_marker_y"] = pd.NA
    failures["reviewed"] = False
    failures["review_notes"] = ""
    manifest = output / "failure_manifest.csv"
    if manifest.exists():
        old = pd.read_csv(manifest)
        manual = [
            "manual_failure_stage", "manual_first_anomaly_step", "manual_marker_x",
            "manual_marker_y", "reviewed", "review_notes"
        ]
        available = [column for column in KEYS + manual if column in old]
        failures = failures.merge(old[available], on=KEYS, how="left", suffixes=("", "_old"))
        for column in manual:
            old_column = f"{column}_old"
            if old_column in failures:
                failures[column] = failures[old_column].where(
                    failures[old_column].notna(), failures[column]
                )
                failures.drop(columns=old_column, inplace=True)
    review_path = Path(args.reviews)
    if review_path.exists():
        review_config = load_yaml(review_path)
        for review in review_config.get("reviews", []):
            mask = pd.Series(True, index=failures.index)
            for column in KEYS:
                expected = review[column]
                if column == "task_id":
                    mask &= failures[column].astype(int).eq(int(expected))
                else:
                    mask &= failures[column].astype(str).eq(str(expected))
            matched = int(mask.sum())
            if matched != 1:
                raise ValueError(f"Failure review must match exactly one row, matched={matched}: {review}")
            for column in manual:
                if column in review:
                    failures.loc[mask, column] = review[column]
    output.mkdir(parents=True, exist_ok=True)
    failures.to_csv(manifest, index=False)
    failures["reviewed"] = failures["reviewed"].fillna(False).astype(str).str.lower().isin(
        {"true", "1", "yes", "y"}
    )
    manual_stage = failures["manual_failure_stage"].fillna("").astype(str)
    failures["effective_failure_stage"] = failures["automatic_failure_stage"]
    failures.loc[manual_stage.ne(""), "effective_failure_stage"] = manual_stage[manual_stage.ne("")]
    all_counts = (
        failures.groupby(["source", "condition", "task_id", "effective_failure_stage"], dropna=False)
        .agg(failures=("state_id", "size"), reviewed=("reviewed", "sum"))
        .reset_index()
    )
    all_counts.to_csv(output / "failure_counts_all.csv", index=False)
    # Table 4 in the article is the 60-episode-per-condition Layout ablation.
    # Keep Object-suite and Action-step failures in the all-source audit file,
    # but never mix them into the condition-comparison table.
    counts = all_counts[all_counts["source"].eq("layout_ablation")].copy()
    counts.to_csv(output / "failure_counts.csv", index=False)
    with RunLogger("content_failure_analysis", context={"failures": len(failures)}) as log:
        log.artifact(manifest, kind="manual_review_manifest", rows=len(failures))
        log.artifact(output / "failure_counts.csv", kind="failure_summary", rows=len(counts))
        log.artifact(output / "failure_counts_all.csv", kind="failure_summary_all", rows=len(all_counts))
    print(manifest)
    print(output / "failure_counts.csv")


if __name__ == "__main__":
    main()
