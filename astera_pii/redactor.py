"""Zero-PyTorch CPU ONNXRuntime PII Redactor with Sliding-Window Chunking,
Checksum Hybrid Fusion, Runtime RedactionPolicy, and Reversible Pseudonymization."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from .checksum_validators import (
    CANONICAL_29_ENTITIES,
    Span,
    detect_deterministic_spans,
    fuse_neural_and_deterministic,
    pseudonymize as _pseudonymize,
)

LABEL_LIST = ["O"] + [f"{p}-{e}" for e in CANONICAL_29_ENTITIES for p in ("B", "I")]
ID2LABEL = {i: l for i, l in enumerate(LABEL_LIST)}

TIER_REPOS = {
    "pro": "Solstrel-Labs/solstrel-pii-redactor-eu-pro",
    "small": "Solstrel-Labs/solstrel-pii-redactor-eu-small",
    "nano": "Solstrel-Labs/solstrel-pii-redactor-eu-nano",
}


@dataclass
class RedactionPolicy:
    """Zero-retrain localization policy for country- or company-specific PII rules."""
    mode: str = "balanced"  # "balanced" | "regulatory" (boosts recall on ambiguous tokens)
    include_entities: set[str] | None = None
    exclude_entities: set[str] = field(default_factory=set)
    custom_patterns: dict[str, str] = field(default_factory=dict)  # e.g. {"NZ_IRD": r"\b\d{2,3}-\d{3}-\d{3}\b"}
    use_checksum_hybrid: bool = True
    downgrade_invalid_cc: bool = True
    suppress_greetings: bool = True


class PIIRedactor:
    def __init__(self, onnx_path: str | Path, tokenizer_path: str | Path, threads: int | None = None):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or max(1, min(4, os.cpu_count() or 2))
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.pad_id = self.tok.token_to_id("<pad>") or 0

    @classmethod
    def from_pretrained(cls, tier_or_repo: str = "small", threads: int | None = None) -> "PIIRedactor":
        repo_id = TIER_REPOS.get(tier_or_repo.lower(), tier_or_repo)
        # Load config.json for label metadata & standard Hub resolution
        try:
            hf_hub_download(repo_id=repo_id, filename="config.json")
        except Exception:
            pass
        try:
            onnx_p = hf_hub_download(repo_id=repo_id, filename="onnx/model_quantized.onnx")
        except Exception:
            onnx_p = hf_hub_download(repo_id=repo_id, filename="model.onnx")
        tok_p = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
        return cls(onnx_p, tok_p, threads=threads)

    def _decode_window(self, text: str, offsets: list[tuple[int, int]], pids: np.ndarray) -> list[Span]:
        spans: list[Span] = []
        cur_l = None; cs = ce = -1
        for (s, e), p in zip(offsets, pids):
            if s == 0 and e == 0:
                if cur_l: spans.append(Span(cs, ce, cur_l, text[cs:ce], 0.9, "neural")); cur_l = None
                continue
            tag = ID2LABEL[int(p)]
            if tag == "O":
                if cur_l: spans.append(Span(cs, ce, cur_l, text[cs:ce], 0.9, "neural")); cur_l = None
            elif tag.startswith("B-"):
                if cur_l: spans.append(Span(cs, ce, cur_l, text[cs:ce], 0.9, "neural"))
                cur_l = tag[2:]; cs, ce = int(s), int(e)
            elif tag.startswith("I-"):
                lbl = tag[2:]
                if cur_l == lbl: ce = int(e)
                else:
                    if cur_l: spans.append(Span(cs, ce, cur_l, text[cs:ce], 0.9, "neural"))
                    cur_l = lbl; cs, ce = int(s), int(e)
        if cur_l:
            spans.append(Span(cs, ce, cur_l, text[cs:ce], 0.9, "neural"))
        return spans

    def detect(self, text: str, policy: RedactionPolicy | None = None, max_length: int = 384, stride: int = 128) -> list[Span]:
        pol = policy or RedactionPolicy()
        enc = self.tok.encode(text)
        ids_all, offs_all = enc.ids, enc.offsets
        step = max(64, max_length - stride)
        neural_spans: list[Span] = []
        for start_i in range(0, max(1, len(ids_all)), step):
            w_ids = ids_all[start_i : start_i + max_length]
            w_offs = offs_all[start_i : start_i + max_length]
            if not w_ids:
                break
            ids_a = np.asarray([w_ids], dtype=np.int64)
            msk_a = np.ones_like(ids_a)
            logits = self.sess.run(None, {"input_ids": ids_a, "attention_mask": msk_a})[0][0]
            if pol.mode == "regulatory":
                logits = logits.copy()
                logits[:, 0] -= 1.25  # Boost recall on ambiguous boundary tokens
            neural_spans.extend(self._decode_window(text, w_offs, logits.argmax(-1)))
            if start_i + max_length >= len(ids_all):
                break

        det_spans = detect_deterministic_spans(text) if pol.use_checksum_hybrid else []
        for custom_lbl, pattern in pol.custom_patterns.items():
            for m in re.finditer(pattern, text):
                det_spans.append(Span(m.start(), m.end(), custom_lbl, m.group(0), 1.0, "deterministic"))

        merged = fuse_neural_and_deterministic(
            neural_spans,
            det_spans,
            downgrade_invalid_cc=pol.downgrade_invalid_cc,
            suppress_greetings=pol.suppress_greetings,
            text=text,
        )
        out = []
        for sp in merged:
            if pol.include_entities is not None and sp.label not in pol.include_entities:
                continue
            if sp.label in pol.exclude_entities:
                continue
            out.append(sp)
        return out

    def pseudonymize(self, text: str, policy: RedactionPolicy | None = None) -> tuple[str, dict[str, str]]:
        spans = self.detect(text, policy=policy)
        return _pseudonymize(text, spans)

    def redact(self, text: str, policy: RedactionPolicy | None = None, replacement: str = "[REDACTED]") -> str:
        spans = self.detect(text, policy=policy)
        parts, cur = [], 0
        for sp in sorted(spans, key=lambda s: s.start):
            if sp.start < cur: continue
            parts.append(text[cur:sp.start])
            parts.append(replacement)
            cur = sp.end
        parts.append(text[cur:])
        return "".join(parts)
