r"""Rewrite the expected values in ``tests/evaluation/vectors`` from reference libraries.

The libraries are test oracles, never dependencies, so each group runs in a
throwaway environment. This script is run by hand; nothing imports it.

    uvx --with scikit-learn==1.7.2 --with torchmetrics==1.8.2 \
        python scripts/gen_evaluation_vectors.py classification
    uvx --with scikit-learn==1.7.2 python scripts/gen_evaluation_vectors.py regression
    uvx --with rouge-score==0.1.2 --with torchmetrics==1.8.2 --with sacrebleu==2.6.0 \
        --with dagnam-contracts==0.5.0 python scripts/gen_evaluation_vectors.py text
    uvx --with torchmetrics==1.8.2 python scripts/gen_evaluation_vectors.py vision
    uvx --with scikit-learn==1.7.2 python scripts/gen_evaluation_vectors.py retrieval
    uvx --with scikit-learn==1.7.2 --with scipy==1.16.2 \
        python scripts/gen_evaluation_vectors.py generative

Read the diff it leaves: a changed value is a disagreement with the reference.

``old_platform.json`` needs no library. It was produced by the two functions the
platform first scored with, which ``dagnam.evaluation`` must keep agreeing with::

    def accuracy(labels, preds):
        if not labels:
            return 0.0
        return sum(1 for a, b in zip(labels, preds) if a == b) / len(labels)

    def macro_f1(labels, preds):
        classes = sorted(set(labels) | set(preds))
        if not classes:
            return 0.0
        scores = []
        for cls in classes:
            tp = sum(1 for a, b in zip(labels, preds) if a == cls and b == cls)
            fp = sum(1 for a, b in zip(labels, preds) if a != cls and b == cls)
            fn = sum(1 for a, b in zip(labels, preds) if a == cls and b != cls)
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            scores.append(
                2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            )
        return sum(scores) / len(scores)
"""

from __future__ import annotations

from collections.abc import Callable
from importlib.metadata import version
import json
from pathlib import Path
import sys
from typing import Any

VECTORS = Path(__file__).resolve().parents[1] / "tests" / "evaluation" / "vectors"

Oracle = Callable[[Any, Any, dict[str, Any]], float]


def classification() -> tuple[dict[str, Oracle], list[str]]:
    import numpy as np
    from sklearn import metrics as sk
    import torch
    from torchmetrics.functional.classification import multiclass_calibration_error

    def labels(measure: Callable[..., float], **options: Any) -> Oracle:
        return lambda p, r, params: measure(r, np.argmax(p, axis=1), **options)

    def roc_auc(p: Any, r: Any, params: dict[str, Any]) -> float:
        scores = np.asarray(p)
        if scores.shape[1] == 2:
            return sk.roc_auc_score(r, scores[:, 1])
        return sk.roc_auc_score(r, scores, multi_class="ovr", average="macro")

    def ece(p: Any, r: Any, params: dict[str, Any]) -> float:
        return float(
            multiclass_calibration_error(
                torch.tensor(p, dtype=torch.float64),
                torch.tensor(r),
                num_classes=len(p[0]),
                n_bins=params["bins"],
                norm="l1",
            )
        )

    return {
        "accuracy@1": labels(sk.accuracy_score),
        "balanced-accuracy@1": labels(sk.balanced_accuracy_score),
        "macro-f1@1": labels(sk.f1_score, average="macro"),
        "micro-f1@1": labels(sk.f1_score, average="micro"),
        "weighted-f1@1": labels(sk.f1_score, average="weighted"),
        "macro-precision@1": labels(sk.precision_score, average="macro", zero_division=0),
        "macro-recall@1": labels(sk.recall_score, average="macro", zero_division=0),
        "mcc@1": labels(sk.matthews_corrcoef),
        "top-k-accuracy@1": lambda p, r, params: sk.top_k_accuracy_score(
            r, np.asarray(p), k=params["k"]
        ),
        "log-loss@1": lambda p, r, params: sk.log_loss(r, p),
        "roc-auc@1": roc_auc,
        "ece@1": ece,
    }, ["scikit-learn", "torchmetrics"]


def regression() -> tuple[dict[str, Oracle], list[str]]:
    from sklearn import metrics as sk

    def plain(measure: Callable[..., float]) -> Oracle:
        return lambda p, r, params: measure(r, p)

    return {
        "mae@1": plain(sk.mean_absolute_error),
        "mse@1": plain(sk.mean_squared_error),
        "rmse@1": plain(sk.root_mean_squared_error),
        "r2@1": plain(sk.r2_score),
        "mape@1": plain(sk.mean_absolute_percentage_error),
    }, ["scikit-learn"]


def text() -> tuple[dict[str, Oracle], list[str]]:
    from dagnam_contracts.audit.scoring import normalize_label
    from rouge_score import rouge_scorer
    from sacrebleu.metrics import BLEU, CHRF
    from torchmetrics.functional.text import char_error_rate, word_error_rate

    class Words:
        def tokenize(self, text: str) -> list[str]:
            return normalize_label(text).split()

    rouge = rouge_scorer.RougeScorer(["rougeL"], tokenizer=Words())

    def rouge_l(p: Any, r: Any, params: dict[str, Any]) -> float:
        rows = [rouge.score(t, o)["rougeL"].fmeasure for o, t in zip(p, r, strict=True)]
        return sum(rows) / len(rows)

    return {
        "rouge-l@1": rouge_l,
        "wer@1": lambda p, r, params: float(word_error_rate(p, r)),
        "cer@1": lambda p, r, params: float(char_error_rate(p, r)),
        "bleu@1": lambda p, r, params: BLEU().corpus_score(p, [r]).score,
        "chrf@1": lambda p, r, params: CHRF().corpus_score(p, [r]).score,
    }, ["rouge-score", "torchmetrics", "sacrebleu"]


def vision() -> tuple[dict[str, Oracle], list[str]]:
    import torch
    from torchmetrics.functional import image
    from torchmetrics.functional.classification import (
        multiclass_accuracy,
        multiclass_f1_score,
        multiclass_jaccard_index,
    )

    def masks(measure: Callable[..., Any], **options: Any) -> Oracle:
        def oracle(p: Any, r: Any, params: dict[str, Any]) -> float:
            predicted, truth = torch.tensor(p), torch.tensor(r)
            classes = int(max(predicted.max(), truth.max())) + 1
            ignore = params.get("ignore_index")
            return float(measure(predicted, truth, classes, ignore_index=ignore, **options))

        return oracle

    def images(measure: Callable[..., Any]) -> Oracle:
        def oracle(p: Any, r: Any, params: dict[str, Any]) -> float:
            predicted = torch.tensor(p, dtype=torch.float64)
            truth = torch.tensor(r, dtype=torch.float64)
            return float(measure(predicted, truth))

        return oracle

    return {
        "mean-iou@1": masks(multiclass_jaccard_index, average="macro"),
        "dice@1": masks(multiclass_f1_score, average="macro"),
        "pixel-accuracy@1": masks(multiclass_accuracy, average="micro"),
        "reconstruction-mse@1": images(lambda p, t: ((p - t) ** 2).mean()),
        "psnr@1": images(lambda p, t: image.peak_signal_noise_ratio(p, t, data_range=1.0)),
        "ssim@1": images(
            lambda p, t: image.structural_similarity_index_measure(p, t, data_range=1.0)
        ),
    }, ["torchmetrics"]


def retrieval() -> tuple[dict[str, Oracle], list[str]]:
    import numpy as np
    from sklearn import metrics as sk
    from sklearn.metrics.pairwise import cosine_similarity

    def recall(p: Any, r: Any, params: dict[str, Any]) -> float:
        rows = np.arange(len(p))
        return sk.top_k_accuracy_score(rows, cosine_similarity(p, r), k=params["k"])

    def ndcg(p: Any, r: Any, params: dict[str, Any]) -> float:
        return sk.ndcg_score(np.eye(len(p)), cosine_similarity(p, r), k=params["k"])

    # No library scores a cut-off MRR or a triplet as defined here: those stay hand-computed.
    return {"pair-recall@1": recall, "ndcg@1": ndcg}, ["scikit-learn"]


def generative() -> tuple[dict[str, Oracle], list[str]]:
    import numpy as np
    from scipy.linalg import sqrtm
    from sklearn.metrics.pairwise import polynomial_kernel

    def fid(p: Any, r: Any, params: dict[str, Any]) -> float:
        first, second = np.cov(p, rowvar=False), np.cov(r, rowvar=False)
        gap = np.mean(p, axis=0) - np.mean(r, axis=0)
        root = np.real(sqrtm(first @ second))
        return float(gap @ gap + np.trace(first + second - 2 * root))

    def kid(p: Any, r: Any, params: dict[str, Any]) -> float:
        # Equal sides no larger than a subset: every subset is the whole set.
        size = len(p)
        within = sum(
            (k.sum() - np.trace(k)) / (size * (size - 1))
            for k in (polynomial_kernel(p), polynomial_kernel(r))
        )
        return float(within - 2 * polynomial_kernel(p, r).mean())

    return {"fid@1": fid, "kid@1": kid}, ["scipy", "scikit-learn"]


GROUPS = {
    "classification": classification,
    "regression": regression,
    "text": text,
    "vision": vision,
    "retrieval": retrieval,
    "generative": generative,
}


def main(group: str) -> None:
    oracles, libraries = GROUPS[group]()
    path = VECTORS / f"{group}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for case in data["cases"]:
        if case["key"] not in oracles:
            continue  # no reference library defines it: the hand value stands
        inputs = data["inputs"][case["input"]]
        case["value"] = float(
            oracles[case["key"]](inputs["predictions"], inputs["references"], case["params"])
        )
    data["source"] = ", ".join(f"{name} {version(name)}" for name in libraries)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
