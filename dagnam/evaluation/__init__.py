"""Evaluation metrics, computed the same way wherever a model is scored.

Needs numpy and ``dagnam_contracts`` only: no account and no network.

    >>> from dagnam.evaluation import score
    >>> score("accuracy@1", [[0.9, 0.1], [0.2, 0.8]], [0, 0]).value
    0.5

``predictions`` and ``references`` depend on what the model yields:

==================  ============================================  ==================================
model output        predictions                                   references
==================  ============================================  ==================================
class scores        ``[rows, classes]`` logits or probabilities   class indices ``[rows]``
numbers             ``[rows]``                                    ``[rows]``
text                list of strings                               list of strings
token log probs     per token (see ``language``)                  per token (see ``language``)
masks               integer class per pixel                       the same shape
embeddings          anchors ``[rows, width]``                     positives (see ``retrieval``)
reconstructions     ``[images, ...]``                             the same shape
samples             features of generated images                  features of real images
loss                mean loss of each batch                       examples in each batch
==================  ============================================  ==================================
"""

from __future__ import annotations

from dagnam.evaluation._base import Score, Scorer
from dagnam.evaluation._registry import keys, score, scorer
from dagnam.evaluation.report import write_report

__all__ = ["Score", "Scorer", "keys", "score", "scorer", "write_report"]
