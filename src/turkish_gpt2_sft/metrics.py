"""Pure-Python ROUGE-1, ROUGE-L, and TF-IDF cosine similarity evaluator."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

TOKEN_RE = re.compile(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9]+", re.UNICODE)


@dataclass(frozen=True)
class ResponseMetrics:
    """Lexical overlap and cosine similarity between reference and generated Turkish answers."""

    rouge1_f1: float
    rougel_f1: float
    token_cosine: float


class ResponseEvaluator:
    """Evaluates generated Turkish instruction responses without external model downloads."""

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return [tok.lower() for tok in TOKEN_RE.findall(text)]

    @staticmethod
    def _lcs(a: list[str], b: list[str]) -> int:
        prev = [0] * (len(b) + 1)
        for ta in a:
            curr = [0] * (len(b) + 1)
            for j, tb in enumerate(b, start=1):
                curr[j] = prev[j - 1] + 1 if ta == tb else max(prev[j], curr[j - 1])
            prev = curr
        return prev[-1]

    def score(self, reference: str, prediction: str) -> ResponseMetrics:
        ref = self.tokenize(reference)
        pred = self.tokenize(prediction)
        if not ref or not pred:
            return ResponseMetrics(0.0, 0.0, 0.0)

        rc, pc = Counter(ref), Counter(pred)
        overlap = sum((rc & pc).values())
        p = overlap / len(pred)
        r = overlap / len(ref)
        r1 = (2 * p * r / (p + r)) if (p + r) else 0.0

        lcs = self._lcs(ref, pred)
        lp, lr = lcs / len(pred), lcs / len(ref)
        rl = (2 * lp * lr / (lp + lr)) if (lp + lr) else 0.0

        dot = sum(rc[k] * pc[k] for k in rc.keys() & pc.keys())
        nr = math.sqrt(sum(v * v for v in rc.values()))
        np_ = math.sqrt(sum(v * v for v in pc.values()))
        cos = dot / (nr * np_) if (nr and np_) else 0.0
        return ResponseMetrics(rouge1_f1=r1, rougel_f1=rl, token_cosine=cos)
