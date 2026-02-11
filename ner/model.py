"""NER Model: BERT + Word2Vec + BiLSTM + Dynamic Attention + CRF.

This module implements the complete NER architecture that fuses
contextualized BERT embeddings with sequential LSTM embeddings
for improved named entity recognition.

Architecture Overview
---------------------
::

    Input Tokens
         |
         
                                   
                                   
    Word2Vec (V, 300)         BERT (30522, 768)
                                   
                                   
    BiLSTM (W, 512)          Subword (S, 768)
                                   
                                   
                              Pool  Word (W, 768)
                                   
          Fusion 
                     
                     
               Linear (W, C)
                     
                     
                CRF Decode
                     
                     
               Predictions

Modes
-----
* **Word-level only** (``use_bert=False``):
  Word2Vec  LSTM  Linear  CRF

* **BERT fusion** (``use_bert=True``):
  (Word2VecLSTM) + (BERTPool)  Fusion  Linear  CRF
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoModel

from ner.crf_layer import CRFLayer
from ner.fusion_attention import DynamicAttentionFusion

# ------------------------------------------------------------------ #
# Logging                                                              #
# ------------------------------------------------------------------ #
logger = logging.getLogger(__name__)


# ================================================================== #
#  Subword-to-Word Pooling                                             #
# ================================================================== #

def pool_subwords_to_words(
    subword_embeddings: torch.Tensor,
    word_ids_batch: List[List[Optional[int]]],
    max_word_len: int,
) -> torch.Tensor:
    """Pool BERT subword embeddings to word-level representations.

    Strategy: Mean pooling over all subword tokens that belong to the
    same word index.

    Args:
        subword_embeddings: BERT last hidden state.
            Shape: ``(B, S, 768)``
        word_ids_batch: Mapping from subword  word index.
            List of length B, each element is a list of length S
            containing ``Optional[int]`` (None for special tokens).
        max_word_len: Maximum word sequence length across the batch.

    Returns:
        Word-level embeddings.
        Shape: ``(B, W, 768)`` where W = max_word_len.

    Example::

        word_ids = [None, 0, 0, 1, 2, None]  # [CLS] hunt ##ington disease is [SEP]
        subword_emb shape: (1, 6, 768)
        
        word_emb shape: (1, 3, 768)  # [hunt+##ington, disease, is]
    """
    B, S, D = subword_embeddings.shape

    # Initialize output                                   (B, W, D)
    word_embeddings = torch.zeros(
        B, max_word_len, D,
        dtype=subword_embeddings.dtype,
        device=subword_embeddings.device,
    )

    for b in range(B):
        word_ids = word_ids_batch[b]

        # Group subwords by word index
        word_to_subwords: Dict[int, List[int]] = {}
        for s, wid in enumerate(word_ids):
            if wid is not None:
                if wid not in word_to_subwords:
                    word_to_subwords[wid] = []
                word_to_subwords[wid].append(s)

        # Mean pool each word'\''s subwords
        for word_idx, subword_indices in word_to_subwords.items():
            if word_idx < max_word_len:
                # Gather subword embeddings                (num_subwords, D)
                subword_vecs = subword_embeddings[b, subword_indices, :]
                # Mean pool                                (D,)
                word_embeddings[b, word_idx, :] = subword_vecs.mean(dim=0)

    return word_embeddings                                # (B, W, D)


# ================================================================== #
#  Main NER Model                                                      #
# ================================================================== #

class NERModel(nn.Module):
    """Named Entity Recognition model with BERT + LSTM + Fusion + CRF.

    This model supports two operating modes:
    * Word-level: Uses only Word2Vec + BiLSTM
    * BERT fusion: Combines BERT and BiLSTM via attention

    Args:
        vocab_size: Size of the word-level vocabulary.
        embedding_matrix: Pretrained Word2Vec embeddings.
            Shape: ``(vocab_size, 300)``
        num_labels: Number of BIO tags (e.g., 3).
        lstm_hidden: BiLSTM hidden dimension (output will be 2this).
            Default: 256  output 512.
        lstm_layers: Number of BiLSTM layers. Default: 1.
        dropout: Dropout probability. Default: 0.1.
        use_bert: If ``True``, enable BERT fusion path.
        bert_model_name: HuggingFace BERT model name.
            Default: ``"bert-base-uncased"``.

    Attributes:
        embedding: Word2Vec embedding layer (vocab_size, 300).
        lstm: BiLSTM layer.
        bert: BERT model (optional, loaded if use_bert=True).
        fusion: Dynamic attention fusion module (optional).
        classifier: Linear layer projecting to num_labels.
        crf: CRF layer for structured prediction.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_matrix: torch.Tensor,
        num_labels: int,
        lstm_hidden: int = 256,
        lstm_layers: int = 1,
        dropout: float = 0.1,
        use_bert: bool = False,
        bert_model_name: str = "bert-base-uncased",
    ) -> None:
        super().__init__()

        self.vocab_size = vocab_size
        self.num_labels = num_labels
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers
        self.dropout_p = dropout
        self.use_bert = use_bert
        self.bert_model_name = bert_model_name

        # ---- Word2Vec Embedding ---- #
        self.embedding = nn.Embedding.from_pretrained(
            embedding_matrix,
            freeze=False,
            padding_idx=0,
        )
        embedding_dim = embedding_matrix.shape[1]         # 300

        # ---- BiLSTM ---- #
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        lstm_output_dim = lstm_hidden * 2                 # 512

        # ---- BERT (optional) ---- #
        if self.use_bert:
            logger.info("Loading BERT model: %s", bert_model_name)
            self.bert = AutoModel.from_pretrained(bert_model_name)
            bert_dim = self.bert.config.hidden_size       # 768

            # Fusion module
            self.fusion = DynamicAttentionFusion(
                lstm_dim=lstm_output_dim,
                bert_dim=bert_dim,
                common_dim=lstm_output_dim,
                dropout=dropout,
            )
            classifier_input_dim = lstm_output_dim        # 512 (fused)
        else:
            self.bert = None
            self.fusion = None
            classifier_input_dim = lstm_output_dim        # 512 (LSTM only)

        # ---- Classifier + CRF ---- #
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(classifier_input_dim, num_labels)
        self.crf = CRFLayer(num_labels=num_labels)

        # ---- Log model size ---- #
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        logger.info(
            "NERModel initialized: vocab=%d, labels=%d, lstm_hidden=%d, "
            "use_bert=%s",
            vocab_size, num_labels, lstm_hidden, use_bert,
        )
        logger.info(
            "Total params: %d (%.2fM), Trainable: %d (%.2fM)",
            total_params, total_params / 1e6,
            trainable_params, trainable_params / 1e6,
        )

    def forward(
        self,
        input_ids: torch.Tensor = None,                      # DEPRECATED (backward compat)
        word_input_ids: torch.Tensor = None,                 # NEW: (B, W) word vocab IDs
        subword_input_ids: torch.Tensor = None,              # NEW: (B, S) BERT subword IDs
        attention_mask: torch.Tensor = None,
        labels: Optional[torch.Tensor] = None,
        word_ids: Optional[List[List[Optional[int]]]] = None,
    ) -> Dict[str, Any]:
        """Forward pass through the model (Step 5: Dual-Stream Support).

        Args:
            input_ids: DEPRECATED - use word_input_ids instead
            word_input_ids: (B, W) word-level vocab IDs for LSTM path
            subword_input_ids: (B, S) BERT subword IDs for fusion path
            input_ids: Token IDs.
                * Word-level mode: ``(B, W)`` - vocab indices
                * BERT mode: ``(B, S)`` - BERT subword indices
            attention_mask: Mask for valid positions.
                * Word-level: ``(B, W)``
                * BERT mode: ``(B, S)``
            labels: Optional true labels for loss computation.
                * Word-level: ``(B, W)``
                * BERT mode: ``(B, S)`` but loss only on word positions
            word_ids: Required in BERT mode.
                List of length B, each is a list of length S mapping
                subword  word index.

        Returns:
            Dict with:
            * ``loss`` (Tensor, scalar): NLL loss (if labels provided)
            * ``predictions`` (List[List[int]]): Decoded tag sequences

        Shapes:
            Word-level mode:
                input_ids: (B, W)
                lstm_out: (B, W, 512)
                emissions: (B, W, num_labels)

            BERT fusion mode:
                input_ids: (B, S)
                bert_out: (B, S, 768)
                word_embeddings: (B, W, 768)
                lstm_out: (B, W, 512)
                fused: (B, W, 512)
                emissions: (B, W, num_labels)
        """
        # Backward compatibility: input_ids -> word_input_ids
        if input_ids is not None and word_input_ids is None:
            word_input_ids = input_ids
        
        if word_input_ids is None:
            raise ValueError("Must provide word_input_ids (or input_ids for backward compat)")
        
        B = word_input_ids.shape[0]
        is_dual_stream = (self.use_bert and subword_input_ids is not None)

        # Dispatch
        if not is_dual_stream:
            return self._forward_word_level(word_input_ids, attention_mask, labels)
        else:
            return self._forward_bert_fusion(
                word_input_ids, subword_input_ids, attention_mask, labels, word_ids,
            )
    def _forward_word_level(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Word-level only path: Word2Vec  LSTM  CRF.

        Args:
            input_ids: Word-level token IDs. Shape: ``(B, W)``
            attention_mask: Validity mask. Shape: ``(B, W)``
            labels: Optional true labels. Shape: ``(B, W)``

        Returns:
            Dict with ``loss`` and ``predictions``.
        """
        # Embedding lookup                                 (B, W)  (B, W, 300)
        embedded = self.embedding(input_ids)
        embedded = self.dropout(embedded)

        # BiLSTM with packing for efficiency
        lengths = attention_mask.sum(dim=1).cpu()         # (B,)
        packed = pack_padded_sequence(
            embedded,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        lstm_out, _ = self.lstm(packed)                   # (B, W, 512)
        lstm_out, _ = pad_packed_sequence(
            lstm_out,
            batch_first=True,
        )

        # Classifier                                        (B, W, 512)  (B, W, C)
        lstm_out = self.dropout(lstm_out)
        emissions = self.classifier(lstm_out)

        # CRF decode
        mask = attention_mask.bool()                      # (B, W)
        predictions = self.crf.decode(emissions, mask)    # List[List[int]]

        # Loss (if labels provided)
        output = {"predictions": predictions}
        if labels is not None:
            loss = self.crf(emissions, labels, mask)
            output["loss"] = loss

        return output

    def _forward_bert_fusion(
        self,
        word_input_ids: torch.Tensor,                        # (B, W)
        subword_input_ids: torch.Tensor,                     # (B, S)
        attention_mask: torch.Tensor,                        # (B, S)
        labels: Optional[torch.Tensor] = None,               # (B, W)
        word_ids: Optional[List[List[Optional[int]]]] = None,
    ) -> Dict[str, Any]:
        """BERT fusion path: (LSTM + BERTPool)  Fusion  CRF.

        Args:
            word_input_ids: Word-level token IDs for LSTM path. Shape: `(B, W)`
            subword_input_ids: BERT subword token IDs. Shape: `(B, S)`
            attention_mask: Subword mask. Shape: `(B, S)`
            labels: Optional true labels (word-level). Shape: `(B, W)`
            word_ids: Subwordword mapping. List of length B.

        Returns:
            Dict with `loss` and `predictions`.
        """
        if word_ids is None:
            raise ValueError("word_ids required for BERT fusion mode")

        B, W = word_input_ids.shape
        S = subword_input_ids.shape[1]

        # ============================================================ #
        # Step 1: LSTM Path (WORD-LEVEL) - FIXED in Step 5            #
        # ============================================================ #
        # Embed: (B, W) -> (B, W, 300)
        lstm_embed = self.embedding(word_input_ids)
        lstm_embed = self.dropout(lstm_embed)

        # BiLSTM: (B, W, 300) -> (B, W, 512)
        lstm_output, _ = self.lstm(lstm_embed)
        lstm_output = self.dropout(lstm_output)

        # STEP 5 ASSERTION: Verify LSTM is not zero
        assert lstm_output.abs().sum() > 0, \
            "LSTM output is all zeros! Check word_input_ids."

        # ============================================================ #
        # Step 2: BERT Path (SUBWORD-LEVEL)
        # ============================================================ #
        # Get BERT embeddings                              (B, S)  (B, S, 768)
        bert_output = self.bert(
            input_ids=subword_input_ids,
            attention_mask=attention_mask,
        )
        bert_embeddings = bert_output.last_hidden_state   # (B, S, 768)

        # Pool subwords to words                           (B, S, 768)  (B, W, 768)
        bert_word_embeddings = pool_subwords_to_words(
            bert_embeddings,
            word_ids,
            W,
        )

        # ============================================================ #
        # Step 3: Fusion (Dynamic Attention)
        # ============================================================ #
        # Create word-level mask
        word_mask = torch.zeros(
            B, W,
            dtype=torch.float,
            device=word_input_ids.device,
        )                                                 # (B, W)
        
        for b in range(B):
            valid_word_ids = [wid for wid in word_ids[b] if wid is not None]
            if valid_word_ids:
                max_wid = max(valid_word_ids)
                word_mask[b, :max_wid + 1] = 1.0

        # Fuse LSTM and BERT                               (B, W, 512) + (B, W, 768)  (B, W, 512)
        fused_features = self.fusion(
            lstm_output=lstm_output,
            bert_word_embeddings=bert_word_embeddings,
            mask=word_mask,
        )

        # ============================================================ #
        # Step 4: Classifier
        # ============================================================ #
        emissions = self.classifier(fused_features)       # (B, W, 512)  (B, W, C)

        # ============================================================ #
        # Step 5: CRF Decode
        # ============================================================ #
        mask = word_mask.bool()                           # (B, W)
        predictions = self.crf.decode(emissions, mask)    # List[List[int]]

        # ============================================================ #
        # Step 6: Loss (if labels provided)
        # ============================================================ #
        output = {"predictions": predictions}
        if labels is not None:
            loss = self.crf(emissions, labels, mask)
            output["loss"] = loss

        return output

    def _pool_subwords_to_words(
        self,
        subword_embeddings: torch.Tensor,
        word_ids_batch: List[List[Optional[int]]],
        max_word_len: int,
    ) -> torch.Tensor:
        """Instance method wrapper for pool_subwords_to_words.
        
        Kept for backward compatibility.
        """
        return pool_subwords_to_words(
            subword_embeddings,
            word_ids_batch,
            max_word_len,
        )


# ================================================================== #
#  Smoke Test                                                          #
# ================================================================== #
