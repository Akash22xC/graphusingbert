"""Dynamic Attention Fusion Module for NER.

This module implements the attention-based fusion mechanism that
combines BERT contextual embeddings with LSTM sequential embeddings
for improved NER performance.

The fusion strategy computes position-wise attention weights that
dynamically balance contributions from both paths.

Mathematical Formulation
------------------------
Given:
* LSTM output: L  ℝ^(BW512)
* BERT word embeddings: B  ℝ^(BW768)

Steps:
1. Project BERT to common dimension:
   B_proj = Linear_768512(B)                    # (B, W, 512)

2. Compute sequence-level aggregations:
   L_mean = mean(L, dim=1)                       # (B, 512)
   B_mean = mean(B_proj, dim=1)                  # (B, 512)

3. Compute attention score:
   score = W1L_mean + W2B_mean + b             # (B, 1)
   α = sigmoid(score)                            # (B, 1)

4. Fuse per token:
   F_i = α  L_i + (1-α)  B_proj_i              # (B, W, 512)

The attention weight α is shared across all tokens in a sequence,
providing global fusion control based on sequence-level context.
"""

from __future__ import annotations

import logging
from typing import Tuple

import torch
import torch.nn as nn

# ------------------------------------------------------------------ #
# Logging                                                              #
# ------------------------------------------------------------------ #
logger = logging.getLogger(__name__)


# ================================================================== #
#  Dynamic Attention Fusion                                            #
# ================================================================== #

class DynamicAttentionFusion(nn.Module):
    """Attention-based fusion of LSTM and BERT embeddings.

    This module learns to dynamically balance BERT contextual
    embeddings and LSTM sequential embeddings using a global
    attention mechanism computed from sequence-level statistics.

    Args:
        lstm_dim: LSTM output dimension (bidirectional, so 2hidden).
        bert_dim: BERT embedding dimension (768 for bert-base).
        common_dim: Target fusion dimension (should match lstm_dim).
        dropout: Dropout probability (default 0.1).

    Attributes:
        bert_proj: Linear projection from BERT dim to common dim.
        W1: Weight matrix for LSTM aggregation.
        W2: Weight matrix for BERT aggregation.
        bias: Bias term for attention computation.
        dropout: Dropout layer.
    """

    def __init__(
        self,
        lstm_dim: int = 512,
        bert_dim: int = 768,
        common_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if lstm_dim != common_dim:
            logger.warning(
                "lstm_dim (%d) != common_dim (%d). "
                "LSTM output will be projected.",
                lstm_dim, common_dim,
            )

        self.lstm_dim = lstm_dim
        self.bert_dim = bert_dim
        self.common_dim = common_dim

        # Project BERT embeddings to common dimension
        self.bert_proj = nn.Linear(bert_dim, common_dim)

        # Attention weights (sequence-level)
        self.W1 = nn.Linear(common_dim, 1, bias=False)
        self.W2 = nn.Linear(common_dim, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(1))

        # Regularization
        self.dropout = nn.Dropout(dropout)

        logger.info(
            "DynamicAttentionFusion initialized: "
            "lstm_dim=%d, bert_dim=%d, common_dim=%d",
            lstm_dim, bert_dim, common_dim,
        )

    def forward(
        self,
        lstm_output: torch.Tensor,
        bert_word_embeddings: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse LSTM and BERT embeddings with dynamic attention.

        Args:
            lstm_output: LSTM hidden states.
                Shape: ``(B, W, lstm_dim)``
            bert_word_embeddings: Word-level BERT embeddings.
                Shape: ``(B, W, bert_dim)``
            mask: Attention mask (1 = real token, 0 = padding).
                Shape: ``(B, W)``

        Returns:
            Fused embeddings.
            Shape: ``(B, W, common_dim)``

        Example::

            >>> fusion = DynamicAttentionFusion()
            >>> lstm_out = torch.randn(4, 20, 512)
            >>> bert_out = torch.randn(4, 20, 768)
            >>> mask = torch.ones(4, 20)
            >>> fused = fusion(lstm_out, bert_out, mask)
            >>> fused.shape
            torch.Size([4, 20, 512])
        """
        B, W, _ = lstm_output.shape

        # ---- Project BERT to common dimension ---- #
        bert_proj = self.bert_proj(bert_word_embeddings)  # (B, W, D)
        bert_proj = self.dropout(bert_proj)

        # ---- Compute sequence-level aggregations ---- #
        # Mask out padding positions before averaging
        mask_expanded = mask.unsqueeze(-1)                # (B, W, 1)

        lstm_masked = lstm_output * mask_expanded         # (B, W, D)
        bert_masked = bert_proj * mask_expanded           # (B, W, D)

        # Sum and divide by actual sequence length
        seq_lens = mask.sum(dim=1, keepdim=True)         # (B, 1)
        seq_lens = seq_lens.clamp(min=1.0)               # Avoid div by 0

        lstm_mean = lstm_masked.sum(dim=1) / seq_lens    # (B, D)
        bert_mean = bert_masked.sum(dim=1) / seq_lens    # (B, D)

        # ---- Compute attention weight ---- #
        score = (
            self.W1(lstm_mean) +                          # (B, 1)
            self.W2(bert_mean) +                          # (B, 1)
            self.bias
        )
        alpha = torch.sigmoid(score)                      # (B, 1)

        # ---- Fuse embeddings ---- #
        # Broadcast alpha across all tokens
        alpha_expanded = alpha.unsqueeze(1)               # (B, 1, 1)

        fused = (
            alpha_expanded * lstm_output +                # (B, W, D)
            (1 - alpha_expanded) * bert_proj
        )

        logger.debug(
            "Fusion: alpha mean=%.4f, std=%.4f",
            alpha.mean().item(),
            alpha.std().item(),
        )

        return fused                                      # (B, W, D)


# ================================================================== #
#  Smoke test                                                          #
# ================================================================== #

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # ---- Test fusion module ---- #
    fusion = DynamicAttentionFusion(
        lstm_dim=512,
        bert_dim=768,
        common_dim=512,
    )

    B, W = 4, 20
    lstm_out = torch.randn(B, W, 512)
    bert_out = torch.randn(B, W, 768)
    mask = torch.ones(B, W)

    # Simulate padding in last 5 positions
    mask[:, -5:] = 0

    fused = fusion(lstm_out, bert_out, mask)

    logger.info("Input shapes:")
    logger.info("  lstm_output: %s", lstm_out.shape)
    logger.info("  bert_word_embeddings: %s", bert_out.shape)
    logger.info("  mask: %s", mask.shape)
    logger.info("Fused output shape: %s", fused.shape)

    assert fused.shape == (B, W, 512), f"Expected (4, 20, 512), got {fused.shape}"

    logger.info("=== fusion_attention.py smoke test passed ===")
