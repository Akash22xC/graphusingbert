"""Conditional Random Field (CRF) Layer for Sequence Labeling.

This module provides a PyTorch-compatible wrapper around the TorchCRF
library, adding support for padding masks and logging.

The CRF layer enforces transition constraints between BIO tags,
preventing invalid sequences (e.g., I-Disease following O) and
providing globally optimal decoding via the Viterbi algorithm.

Mathematical Background
-----------------------
Given sequence emissions E  ℝ^(WC) where C = num_labels,
the CRF models:

P(y|E) = exp(Score(y, E)) / Z(E)

where:
* Score(y, E) = Σ_i E[i, y_i] + Σ_i T[y_i, y_{i+1}]
* T is the learned transition matrix
* Z(E) is the partition function (sum over all possible sequences)

Training objective:
  Loss = -log P(y_true | E)

Decoding:
  y_pred = argmax_y P(y | E)   via Viterbi algorithm
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch
import torch.nn as nn
from TorchCRF import CRF as TorchCRF

# ------------------------------------------------------------------ #
# Logging                                                              #
# ------------------------------------------------------------------ #
logger = logging.getLogger(__name__)


# ================================================================== #
#  CRF Layer Wrapper                                                   #
# ================================================================== #

class CRFLayer(nn.Module):
    """Conditional Random Field layer for sequence tagging.

    This wrapper adds logging and provides a consistent interface
    around the TorchCRF implementation.

    Args:
        num_labels: Number of BIO tags (e.g., 3 for O, B-Disease, I-Disease).
        pad_idx: Optional padding index to ignore in CRF computation.
            Default: ``None`` (mask-based padding handling).

    Attributes:
        crf: Underlying TorchCRF module.
        num_labels: Number of label classes.
    """

    def __init__(
        self,
        num_labels: int,
        pad_idx: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.num_labels = num_labels
        self.pad_idx = pad_idx

        # TorchCRF expects (seq_len, batch, num_labels)
        # We will transpose in forward/decode
        self.crf = TorchCRF(
            num_labels=num_labels,
            pad_idx=pad_idx,
            use_gpu=torch.cuda.is_available(),
        )

        logger.info(
            "CRFLayer initialized: num_labels=%d, pad_idx=%s, gpu=%s",
            num_labels,
            pad_idx,
            torch.cuda.is_available(),
        )

    def forward(
        self,
        emissions: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute negative log-likelihood loss.

        Args:
            emissions: Emission scores from classifier.
                Shape: ``(B, W, num_labels)``
            labels: True label sequence.
                Shape: ``(B, W)``  (LongTensor)
            mask: Optional mask for valid positions (1 = real, 0 = padding).
                Shape: ``(B, W)``

        Returns:
            Negative log-likelihood loss (scalar).

        Note:
            The TorchCRF package used here is batch-first:
            - emissions: (B, W, C)
            - labels: (B, W)
            - mask: (B, W)

            It does not support negative label IDs (e.g. -100). We therefore
            sanitize ignored/padded label positions to a valid label ID.
        """
        if labels.dtype != torch.long:
            labels = labels.long()

        # TorchCRF cannot index with -100; replace ignored labels with 0.
        if (labels < 0).any():
            labels = labels.clone()
            labels[labels < 0] = 0

        if mask is not None and mask.dtype != torch.bool:
            mask = mask.bool()

        # TorchCRF.forward returns per-batch log-likelihood.
        # We minimize negative log-likelihood.
        log_likelihood = self.crf(emissions, labels, mask=mask)

        # Average over batch
        loss = -log_likelihood.mean()

        return loss                                        # scalar

    def decode(
        self,
        emissions: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> List[List[int]]:
        """Viterbi decoding to find most likely label sequence.

        Args:
            emissions: Emission scores.
                Shape: ``(B, W, num_labels)``
            mask: Optional mask (1 = real, 0 = padding).
                Shape: ``(B, W)``

        Returns:
            List of decoded sequences (length B).
            Each sequence is a list of label IDs of length W.

        Example::

            >>> crf = CRFLayer(num_labels=3)
            >>> emissions = torch.randn(2, 10, 3)
            >>> paths = crf.decode(emissions)
            >>> len(paths)
            2
        """
        if mask is not None and mask.dtype != torch.bool:
            mask = mask.bool()

        # TorchCRF returns batch-first ragged paths (valid tokens only).
        paths = self.crf.viterbi_decode(emissions, mask=mask)
        if mask is None:
            return paths

        # Pad to (B, W) with label 0 at masked positions for convenience.
        B, W, _ = emissions.shape
        padded: List[List[int]] = []
        for b in range(B):
            seq = [0] * W
            valid_len = int(mask[b].sum().item())
            seq[:valid_len] = paths[b]
            padded.append(seq)
        return padded


# ================================================================== #
#  Smoke test                                                          #
# ================================================================== #

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    num_labels = 3
    crf = CRFLayer(num_labels=num_labels)

    B, W = 4, 15

    # ---- Test forward (loss computation) ---- #
    emissions = torch.randn(B, W, num_labels)
    labels = torch.randint(0, num_labels, (B, W))
    mask = torch.ones(B, W, dtype=torch.bool)

    # Simulate variable-length sequences
    mask[0, 10:] = False  # First sequence: length 10
    mask[1, 12:] = False  # Second sequence: length 12

    loss = crf(emissions, labels, mask)

    logger.info("Forward pass:")
    logger.info("  emissions: %s", emissions.shape)
    logger.info("  labels: %s", labels.shape)
    logger.info("  mask: %s", mask.shape)
    logger.info("  loss: %.4f", loss.item())

    assert loss.dim() == 0, "Loss should be a scalar"

    # ---- Test decode (Viterbi) ---- #
    predictions = crf.decode(emissions, mask)

    logger.info("Decode (Viterbi):")
    logger.info("  Number of sequences: %d", len(predictions))
    logger.info("  Sequence 0 length: %d", len(predictions[0]))
    logger.info("  Sequence 1 length: %d", len(predictions[1]))
    logger.info("  Sequence 2 length: %d", len(predictions[2]))
    logger.info("  Sequence 0 (first 12): %s", predictions[0][:12])
    logger.info("  Sequence 1 (first 14): %s", predictions[1][:14])

    assert len(predictions) == B
    assert len(predictions[0]) == W
    assert all(0 <= lbl < num_labels for lbl in predictions[0])

    logger.info("=== crf_layer.py smoke test passed ===")
