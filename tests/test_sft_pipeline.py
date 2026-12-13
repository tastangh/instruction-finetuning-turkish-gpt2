"""Unit tests for Turkish GPT-2 LoRA SFT utilities."""

from pathlib import Path

from turkish_gpt2_sft.cli import main as cli_main
from turkish_gpt2_sft.config import TURKISH_GPT2_LARGE, TURKISH_GPT2_MEDIUM
from turkish_gpt2_sft.dataset import InstructionDatasetFormatter
from turkish_gpt2_sft.metrics import ResponseEvaluator


def test_load_test_dataset() -> None:
    records = InstructionDatasetFormatter().load_csv(Path("data/test.csv"), schema="test")
    assert len(records) == 50
    assert "### Talimat:" in records[0]["text"]
    assert "### Yanıt:" in records[0]["text"]


def test_lora_parameter_budget_calculations() -> None:
    med = TURKISH_GPT2_MEDIUM.lora_trainable_params(rank=32)
    lrg = TURKISH_GPT2_LARGE.lora_trainable_params(rank=32)
    assert 0.01 < med / TURKISH_GPT2_MEDIUM.total_params < 0.05
    assert 0.01 < lrg / TURKISH_GPT2_LARGE.total_params < 0.05


def test_response_evaluator_and_cli() -> None:
    ev = ResponseEvaluator()
    m = ev.score("Fotosentez ışık ve su gerektirir", "Fotosentez ışık ve su ile gerçekleşir")
    assert 0.5 < m.rouge1_f1 < 1.0
    assert 0.5 < m.token_cosine < 1.0
    assert cli_main(["--mode", "stats"]) == 0
    assert cli_main(["--mode", "lora-budget"]) == 0
    assert cli_main(["--mode", "preview-test"]) == 0
