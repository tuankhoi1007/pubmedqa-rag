"""Optional cross-encoder rerank for a dense candidate list.

The default engine path does not import this module. ``MedCPTReranker``
loads ``ncbi/MedCPT-Cross-Encoder`` at a pinned revision, scores
``(query, chunk text)`` pairs, and sorts by the raw logit. Equal logits
keep the dense order. Duplicate pubids are not removed here; the caller
keeps every candidate it was given.

Scores are logits, not probabilities and not the dense inner product.
"""

from __future__ import annotations

import logging
import os
import time

MEDCPT_MODEL_ID = "ncbi/MedCPT-Cross-Encoder"
MEDCPT_REVISION = "71caf65d4927987813984f54c284405a13fcca49"
MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 8

logger = logging.getLogger("rag.rerank")


def rerank_indices(scores) -> list[int]:
    """Higher score first. Equal scores keep the dense order."""
    return sorted(range(len(scores)), key=lambda index: (-float(scores[index]), index))


class MedCPTReranker:
    """Score dense candidates with MedCPT in float32.

    ``device`` is the engine device. A CUDA request is never silently
    moved to CPU. The weights load on the first ``load`` or ``rerank``
    call, not at construction.
    """

    def __init__(self, device: str, batch_size: int = DEFAULT_BATCH_SIZE) -> None:
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self._requested_device = device.strip()
        self.batch_size = batch_size
        self.revision = MEDCPT_REVISION
        self.dtype = "float32"
        self.device_name = self._requested_device
        self.num_labels: int | None = None
        self._tokenizer = None
        self._model = None
        self._torch_device = None

    def load(self) -> None:
        """Load the pinned revision once, in float32, on the requested device."""
        if self._model is not None:
            return
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self._requested_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"device {self._requested_device!r} was requested but CUDA is not available"
            )
        device = torch.device(self._requested_device)
        tokenizer = AutoTokenizer.from_pretrained(MEDCPT_MODEL_ID, revision=MEDCPT_REVISION)
        model = AutoModelForSequenceClassification.from_pretrained(
            MEDCPT_MODEL_ID,
            revision=MEDCPT_REVISION,
            dtype=torch.float32,
        )
        model.eval()
        model.to(device)
        observed = getattr(model.config, "_commit_hash", None)
        if isinstance(observed, str) and observed.strip() and observed.strip() != MEDCPT_REVISION:
            raise RuntimeError(
                f"{MEDCPT_MODEL_ID} observed commit {observed} != requested {MEDCPT_REVISION}"
            )
        num_labels = int(model.config.num_labels)
        if num_labels not in (1, 2):
            raise RuntimeError(f"{MEDCPT_MODEL_ID} num_labels={num_labels}, expected 1 or 2")
        parameter = next(model.parameters())
        if parameter.dtype != torch.float32:
            raise RuntimeError(f"MedCPT dtype is {parameter.dtype}, expected float32")
        if parameter.device.type != device.type:
            raise RuntimeError(f"MedCPT parameter is on {parameter.device}, expected {device}")
        self._tokenizer = tokenizer
        self._model = model
        self._torch_device = device
        self.num_labels = num_labels
        self.device_name = str(parameter.device)
        self.revision = MEDCPT_REVISION
        self.dtype = "float32"
        message = (
            f"MedCPT reranker device={self.device_name} dtype=float32 revision={self.revision}"
        )
        logger.info(message)
        print(message, flush=True)

    def rerank(self, query: str, texts: list[str]) -> dict:
        """Return a dense-order permutation, logits, and elapsed milliseconds."""
        self.load()
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not texts:
            raise ValueError("rerank received no passages")
        import torch

        if self._torch_device is not None and self._torch_device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        scores = self._score_texts(query, texts)
        if self._torch_device is not None and self._torch_device.type == "cuda":
            torch.cuda.synchronize()
        return {
            "order": rerank_indices(scores),
            "scores": scores,
            "ms": (time.perf_counter() - started) * 1000.0,
        }

    def count_truncated(self, query: str, texts: list[str]) -> int:
        """Count pairs whose tokens exceed ``MAX_LENGTH`` before truncation."""
        self.load()
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not texts:
            return 0
        tokenizer = self._tokenizer
        if tokenizer is None:
            raise RuntimeError("MedCPTReranker.load() has not been called")
        encoded = tokenizer(
            [query] * len(texts),
            texts,
            add_special_tokens=True,
            padding=False,
            truncation=False,
        )
        return sum(len(ids) > MAX_LENGTH for ids in encoded["input_ids"])

    def _score_texts(self, query: str, texts: list[str]) -> list[float]:
        import torch

        tokenizer = self._tokenizer
        model = self._model
        if tokenizer is None or model is None or self.num_labels is None:
            raise RuntimeError("MedCPTReranker.load() has not been called")
        scores: list[float] = []
        questions = [query] * len(texts)
        for start in range(0, len(texts), self.batch_size):
            stop = min(start + self.batch_size, len(texts))
            encoded = tokenizer(
                questions[start:stop],
                texts[start:stop],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {key: value.to(self._torch_device) for key, value in encoded.items()}
            with torch.inference_mode():
                logits = model(**encoded).logits
            scores.extend(float(value) for value in _logits_to_scores(logits, self.num_labels).float().cpu())
        if len(scores) != len(texts):
            raise RuntimeError(f"scored {len(scores)} pairs, expected {len(texts)}")
        return scores


def _logits_to_scores(logits, num_labels: int):
    """One score per pair. Two labels use the positive-class logit."""
    if num_labels == 1:
        return logits.reshape(-1)
    if num_labels == 2:
        if logits.shape[-1] != 2:
            raise RuntimeError(f"expected 2 logits, got shape {tuple(logits.shape)}")
        return logits[:, 1]
    raise RuntimeError(f"reranker num_labels={num_labels}, expected 1 or 2")
