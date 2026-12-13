# Instruction Fine-Tuning Turkish GPT-2 (LoRA)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Method](https://img.shields.io/badge/Method-LoRA%20SFT%20(r%3D32)-005A9C)
![CI](https://github.com/tastangh/instruction-finetuning-turkish-gpt2/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-Unlicensed-lightgrey)

LoRA supervised fine-tuning (SFT) pipeline and corpus analysis for Turkish GPT-2 backbones (`ytu-ce-cosmos/turkish-gpt2-medium` and `ytu-ce-cosmos/turkish-gpt2-large`) across three progressive Turkish instruction datasets (`v1`: 16,730 human QA pairs, `v2`: 51,563 `merve/turkish_instructions` pairs, `v3`: 68,293 combined pairs) and a 50-question held-out evaluation set ([`data/test.csv`](data/test.csv)).

## Visual Proof

### Instruction Corpus Scale & Target Response Length Distributions
![Corpus Scale and Length](docs/assets/corpus-scale-and-length.png)

### LoRA Trainable Parameter Budget (`c_attn` + `c_proj` across Ranks `r=8..64`)
![LoRA Parameter Budget](docs/assets/lora-parameter-budget.png)

## System Architecture

```mermaid
flowchart LR
    A["Turkish Instruction Corpora<br/>v1 (16.7k), v2 (51.6k), v3 (68.3k)"] --> B["InstructionDatasetFormatter<br/>Prompt/Response Formatting"]
    B --> C["LoRA SFT Config<br/>r=32, alpha=64, lr=5e-5"]
    C --> D["Turkish GPT-2 Backbones<br/>Medium (355M) / Large (774M)"]
    D --> E["ResponseEvaluator & CLI<br/>ROUGE-1, ROUGE-L, Cosine"]
```

## Repository Structure

```text
.
├── .github/workflows/ci.yml
├── data/
│   └── test.csv                              # 50 held-out Turkish QA evaluation pairs
├── docs/
│   ├── assets/
│   │   ├── corpus-scale-and-length.png
│   │   └── lora-parameter-budget.png
│   └── benchmarks/
│       └── corpus_statistics.csv
├── src/turkish_gpt2_sft/
│   ├── __init__.py
│   ├── cli.py
│   ├── config.py
│   ├── dataset.py
│   └── metrics.py
├── tests/
│   └── test_sft_pipeline.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -e .
pytest -v

# Inspect audited corpus statistics
PYTHONPATH=src python3 -m turkish_gpt2_sft.cli --mode stats

# Compute LoRA trainable parameter budgets
PYTHONPATH=src python3 -m turkish_gpt2_sft.cli --mode lora-budget --rank 32

# Preview formatted held-out test set
PYTHONPATH=src python3 -m turkish_gpt2_sft.cli --mode preview-test

# Optional GPU fine-tuning dependencies
pip install -e ".[train]"
```

## Verified Results & Benchmarks

### Audited Corpus Statistics ([`docs/benchmarks/corpus_statistics.csv`](docs/benchmarks/corpus_statistics.csv))
| Dataset Split | Rows | Prompt Mean (words) | Response Mean (words) | Response Median (words) | Response P95 (words) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v1` (Human QA) | 16,730 | 8.3 | 20.7 | 13 | 61 |
| `v2` (`merve/turkish_instructions`) | 51,563 | 8.4 | 37.2 | 22 | 127 |
| `v3` (Combined `v1 + v2`) | 68,293 | 8.4 | 33.1 | 19 | 112 |
| `test` ([`data/test.csv`](data/test.csv)) | 50 | 12.7 | 12.6 | 11 | 27 |

### LoRA Adapter Budget (`r=32`, `alpha=64`, `c_attn` + `c_proj`)
| Backbone | Layers / Hidden | Base Params | LoRA Trainable (`r=32`) | Trainable Share |
| :--- | :---: | :---: | :---: | :---: |
| `ytu-ce-cosmos/turkish-gpt2-medium` | `24L / d=1024` | 354.82M | 8.65M | **2.44%** |
| `ytu-ce-cosmos/turkish-gpt2-large` | `36L / d=1280` | 774.03M | 16.22M | **2.10%** |

## Limitations

- **Training Weights & Raw Corpora Excluded:** The 64 MB of raw `v1/v2/v3` CSV dumps and trained LoRA checkpoint binaries are excluded from git; download `merve/turkish_instructions` from HuggingFace to reproduce full GPU fine-tuning.
- **CPU CI Scope:** Automated tests verify prompt formatting, LoRA budget math, and lexical/cosine response evaluation without requiring CUDA GPUs.

## License

No `LICENSE` file is currently present in this repository. All rights remain with the author unless an open-source license is added.
