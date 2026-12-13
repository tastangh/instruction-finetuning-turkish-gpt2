"""CLI for inspecting corpus statistics, LoRA budgets, and formatting test prompts."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from turkish_gpt2_sft.config import TURKISH_GPT2_LARGE, TURKISH_GPT2_MEDIUM
from turkish_gpt2_sft.dataset import InstructionDatasetFormatter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="turkish-gpt2-sft",
        description="Turkish GPT-2 LoRA instruction fine-tuning utilities.",
    )
    parser.add_argument("--mode", choices=["stats", "lora-budget", "preview-test"], default="stats")
    parser.add_argument("--stats-csv", type=Path, default=Path("docs/benchmarks/corpus_statistics.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--rank", type=int, default=32)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "stats":
        with args.stats_csv.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                print(
                    f"{row['dataset']:<34} rows={int(row['rows']):>6,} "
                    f"prompt_mean={float(row['prompt_mean_words']):>5.1f}w "
                    f"resp_mean={float(row['response_mean_words']):>5.1f}w"
                )
        return 0

    if args.mode == "lora-budget":
        for spec in (TURKISH_GPT2_MEDIUM, TURKISH_GPT2_LARGE):
            trainable = spec.lora_trainable_params(args.rank)
            pct = trainable / spec.total_params * 100.0
            print(f"{spec.model_id:<36} r={args.rank:<2} trainable={trainable:>10,} ({pct:.2f}%)")
        return 0

    records = InstructionDatasetFormatter().load_csv(args.test_csv, schema="test")
    print(f"Loaded {len(records)} formatted test pairs. Sample #1:\n{records[0]['text']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
