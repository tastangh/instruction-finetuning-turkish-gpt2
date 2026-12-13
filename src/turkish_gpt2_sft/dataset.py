"""Formatting utilities for v1 (QA), v2 (instruction), and v3 (combined) Turkish datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class InstructionDatasetFormatter:
    """Normalizes column names and formats Turkish instruction rows into causal-LM text."""

    @staticmethod
    def format_v1_row(question: str, human_answer: str) -> str:
        return f"### Talimat:\n{question.strip()}\n\n### Yanıt:\n{human_answer.strip()}"

    @staticmethod
    def format_instruction_row(instruction: str, context: str | None, output: str) -> str:
        inst = str(instruction).strip()
        out = str(output).strip()
        ctx = "" if context is None or pd.isna(context) else str(context).strip()
        if ctx:
            return f"### Talimat:\n{inst}\n\n### Giriş:\n{ctx}\n\n### Yanıt:\n{out}"
        return f"### Talimat:\n{inst}\n\n### Yanıt:\n{out}"

    def load_csv(self, path: Path, schema: str = "test") -> list[dict[str, str]]:
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        records: list[dict[str, str]] = []
        for _, row in df.iterrows():
            if schema == "v1":
                text = self.format_v1_row(str(row["soru"]), str(row["insan cevabı"]))
            elif schema in {"v2", "v3"}:
                text = self.format_instruction_row(
                    str(row["talimat"]),
                    row.get("giriş"),
                    str(row["çıktı"]),
                )
            elif schema == "test":
                text = self.format_v1_row(str(row["soru"]), str(row["cevap"]))
            else:
                raise ValueError(f"Unsupported schema: {schema}")
            records.append({"text": text})
        return records
