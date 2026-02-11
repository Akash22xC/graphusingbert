"""BERT tokenizer alignment utilities for token-level NER.

This module handles the mapping between word-level tokens (from CoNLL
data) and BERT subword tokens, ensuring that BIO labels are correctly
propagated across subword pieces.

Subword label alignment rules
------------------------------
* **[CLS] / [SEP] / PAD**  label id ``-100``  (ignored by loss)
* **First subword of a word**  inherits the original word-level label
* **Subsequent subwords**:
    - If original label is ``B-XXX``  subword gets ``I-XXX``
    - If original label is ``I-XXX``  subword keeps ``I-XXX``
    - If original label is ``O``      subword keeps ``O``

Example
-------
::

    Word tokens : ["skin",       "tumour"]
    Word labels : ["B-Disease",  "I-Disease"]

    Subwords    : ["[CLS]", "skin", "tu", "##mour", "[SEP]"]
    Sub labels  : [ -100,     1,     2,      2,      -100  ]
                    ^skip   B-Dis  I-Dis   I-Dis    ^skip
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerFast

# ------------------------------------------------------------------ #
# Logging                                                              #
# ------------------------------------------------------------------ #
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Constants                                                            #
# ------------------------------------------------------------------ #
IGNORE_LABEL_ID: int = -100
DEFAULT_BERT_MODEL: str = "bert-base-uncased"


# ================================================================== #
#  Tokenizer loader                                                    #
# ================================================================== #

def load_bert_tokenizer(
    model_name: str = DEFAULT_BERT_MODEL,
) -> PreTrainedTokenizerFast:
    """Load and return a BERT tokenizer.

    Args:
        model_name: HuggingFace model identifier.

    Returns:
        A fast tokenizer instance (required for ``word_ids()``).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    logger.info(
        "Loaded BERT tokenizer: %s  (vocab_size=%d)",
        model_name,
        tokenizer.vocab_size,
    )
    return tokenizer


# ================================================================== #
#  Label alignment                                                     #
# ================================================================== #

def _continuation_label(label: str) -> str:
    """Convert a BIO label to its continuation (inside) form.

    ``B-XXX``  ``I-XXX``; everything else unchanged.

    Args:
        label: Original BIO label string.

    Returns:
        The continuation label string.
    """
    if label.startswith("B-"):
        return "I-" + label[2:]
    return label


def align_labels_with_bert(
    tokens: List[str],
    labels: List[str],
    tokenizer: PreTrainedTokenizerFast,
    label_to_id: Dict[str, int],
    max_length: Optional[int] = None,
) -> Dict[str, Any]:
    """Tokenize word-level tokens with BERT and align BIO labels.

    Each word may produce multiple subword tokens.  The first subword
    inherits the original label; subsequent subwords receive the
    *continuation* label (``B-X`` becomes ``I-X``).  Special tokens
    (``[CLS]``, ``[SEP]``, padding) are assigned ``-100``.

    Args:
        tokens: Word-level token strings, length ``W``.
        labels: BIO label strings aligned with *tokens*, length ``W``.
        tokenizer: A **fast** BERT tokenizer.
        label_to_id: Mapping from label string to integer id.
        max_length: Optional maximum subword length (including special
            tokens).  ``None`` means no truncation.

    Returns:
        Dict with:

        * ``input_ids``      — ``LongTensor``  shape ``(S,)``
        * ``attention_mask`` — ``LongTensor``  shape ``(S,)``
        * ``labels``         — ``LongTensor``  shape ``(S,)``
        * ``word_ids``       — ``List[Optional[int]]`` length ``S``

        where ``S`` is the subword sequence length.

    Raises:
        ValueError: If *tokens* and *labels* have different lengths.

    Example::

        >>> tok = load_bert_tokenizer()
        >>> out = align_labels_with_bert(
        ...     ["skin", "tumour"], ["B-Disease", "I-Disease"],
        ...     tok, {"O": 0, "B-Disease": 1, "I-Disease": 2},
        ... )
        >>> out["labels"]   # [CLS]=-100, skin=1, tu=2, ##mour=2, [SEP]=-100
    """
    if len(tokens) != len(labels):
        raise ValueError(
            f"Token/label length mismatch: {len(tokens)} vs {len(labels)}"
        )

    # ---- subword tokenization ------------------------------------ #
    encoding = tokenizer(
        tokens,
        is_split_into_words=True,
        return_offsets_mapping=True,
        truncation=max_length is not None,
        max_length=max_length,
        padding=False,
        return_tensors=None,            # plain lists first
    )

    word_ids: List[Optional[int]] = encoding.word_ids()

    # ---- align labels -------------------------------------------- #
    aligned_label_ids: List[int] = []
    previous_word_id: Optional[int] = None

    for word_id in word_ids:
        if word_id is None:
            # Special token ([CLS], [SEP], padding)
            aligned_label_ids.append(IGNORE_LABEL_ID)
        elif word_id != previous_word_id:
            # First subword of a new word  original label
            aligned_label_ids.append(
                label_to_id.get(labels[word_id], 0)
            )
        else:
            # Continuation subword  I-XXX form
            cont_label = _continuation_label(labels[word_id])
            aligned_label_ids.append(
                label_to_id.get(cont_label, 0)
            )
        previous_word_id = word_id

    # ---- convert to tensors -------------------------------------- #
    input_ids = torch.tensor(
        encoding["input_ids"], dtype=torch.long,
    )                                                       # (S,)
    attention_mask = torch.tensor(
        encoding["attention_mask"], dtype=torch.long,
    )                                                       # (S,)
    aligned_labels = torch.tensor(
        aligned_label_ids, dtype=torch.long,
    )                                                       # (S,)

    return {
        "input_ids": input_ids,             # (S,) subword ids
        "attention_mask": attention_mask,    # (S,) 1=real, 0=pad
        "labels": aligned_labels,           # (S,) aligned label ids
        "word_ids": word_ids,               # List[Optional[int]] len S
    }


# ================================================================== #
#  Batch-level alignment (convenience)                                 #
# ================================================================== #

def align_batch(
    sentences: List[tuple[List[str], List[str]]],
    tokenizer: PreTrainedTokenizerFast,
    label_to_id: Dict[str, int],
    max_length: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Align an entire batch of sentences.

    Args:
        sentences: List of ``(tokens, labels)`` pairs.
        tokenizer: Fast BERT tokenizer.
        label_to_id: Label-to-id mapping.
        max_length: Optional maximum subword length.

    Returns:
        List of aligned dicts (same structure as
        :func:`align_labels_with_bert`).
    """
    results: List[Dict[str, Any]] = []
    for tokens, labels in sentences:
        results.append(
            align_labels_with_bert(
                tokens, labels, tokenizer, label_to_id, max_length,
            )
        )
    return results


# ================================================================== #
#  Smoke test                                                          #
# ================================================================== #

if __name__ == "__main__":
    import os
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Add project root to path
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, base_dir)

    from ner.dataset import build_label_maps, load_conll

    data_dir = os.path.join(base_dir, "data")
    train_sentences = load_conll(os.path.join(data_dir, "train.tsv"))
    label_to_id, id_to_label = build_label_maps(train_sentences)

    tokenizer = load_bert_tokenizer()

    # --- Test single sentence --- #
    tokens, labels = train_sentences[0]
    result = align_labels_with_bert(tokens, labels, tokenizer, label_to_id)

    logger.info("=== Single sentence alignment ===")
    logger.info("Word tokens  : %s", tokens)
    logger.info("Word labels  : %s", labels)
    logger.info("input_ids    : shape=%s", result["input_ids"].shape)
    logger.info("labels       : shape=%s", result["labels"].shape)
    logger.info("attn_mask    : shape=%s", result["attention_mask"].shape)

    subword_tokens = tokenizer.convert_ids_to_tokens(
        result["input_ids"].tolist()
    )
    logger.info("Subword alignment detail:")
    for i, (sub, lid, wid) in enumerate(
        zip(subword_tokens, result["labels"].tolist(), result["word_ids"])
    ):
        lbl_str = id_to_label.get(lid, "IGNORE") if lid != -100 else "IGNORE"
        logger.info(
            "  %2d  %-20s  label_id=%4d  label=%s  word_id=%s",
            i, sub, lid, lbl_str, wid,
        )

    # --- Test multi-sentence batch --- #
    batch_results = align_batch(
        train_sentences[:4], tokenizer, label_to_id,
    )
    for i, r in enumerate(batch_results):
        logger.info(
            "Sentence %d: subword_len=%d", i, r["input_ids"].shape[0],
        )

    logger.info("=== tokenizer_utils smoke test passed ===")
