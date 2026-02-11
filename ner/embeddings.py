"""Word2Vec embedding preparation for NER.

This module provides utilities to:
1. Train a Word2Vec model on corpus tokens using gensim.
2. Build a PyTorch embedding matrix aligned with the project
   :class:`~ner.dataset.Vocabulary`.

The resulting embedding matrix is designed to be loaded directly
into ``torch.nn.Embedding`` for the Word2Vec + LSTM path of the
BERT + FusionAtt + CRF architecture.

Example
-------
::

    from ner.dataset import Vocabulary, load_conll
    from ner.embeddings import train_word2vec, build_embedding_matrix

    sentences = load_conll("data/train.tsv")
    vocab = Vocabulary.build_from_sentences(sentences)

    token_lists = [toks for toks, _ in sentences]
    w2v = train_word2vec(token_lists, embedding_dim=300)

    matrix = build_embedding_matrix(vocab, w2v, embedding_dim=300)
    # matrix.shape -> (vocab_size, 300)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

import torch
from gensim.models import Word2Vec

if TYPE_CHECKING:
    from ner.dataset import Vocabulary

# ------------------------------------------------------------------ #
# Logging                                                              #
# ------------------------------------------------------------------ #
logger = logging.getLogger(__name__)


# ================================================================== #
#  1. Train Word2Vec                                                   #
# ================================================================== #

def train_word2vec(
    sentences: List[List[str]],
    embedding_dim: int = 300,
    window: int = 5,
    min_count: int = 1,
    workers: int = 4,
    epochs: int = 10,
    seed: int = 42,
    save_path: Optional[str] = None,
) -> Word2Vec:
    """Train a Word2Vec model on tokenised sentences.

    Uses gensim's Skip-gram implementation (``sg=1``) by default for
    better performance on smaller corpora.

    Args:
        sentences: List of token lists (one list per sentence).
        embedding_dim: Dimensionality of the word vectors.
        window: Context window size.
        min_count: Minimum word frequency to be included.
        workers: Number of training threads.
        epochs: Number of training epochs.
        seed: Random seed for reproducibility.
        save_path: If provided, the model is saved to this path.

    Returns:
        A trained :class:`gensim.models.Word2Vec` model.

    Example::

        >>> sents = [["skin", "tumour", "is", "common"]]
        >>> w2v = train_word2vec(sents, embedding_dim=100)
        >>> w2v.wv["skin"].shape
        (100,)
    """
    logger.info(
        "Training Word2Vec: %d sentences, dim=%d, window=%d, "
        "min_count=%d, epochs=%d",
        len(sentences),
        embedding_dim,
        window,
        min_count,
        epochs,
    )

    model = Word2Vec(
        sentences=sentences,
        vector_size=embedding_dim,
        window=window,
        min_count=min_count,
        workers=workers,
        epochs=epochs,
        seed=seed,
        sg=1,                       # Skip-gram
    )

    vocab_size = len(model.wv)
    logger.info(
        "Word2Vec trained: vocab_size=%d, embedding_dim=%d",
        vocab_size,
        embedding_dim,
    )

    if save_path is not None:
        model.save(save_path)
        logger.info("Word2Vec model saved to %s", save_path)

    return model


# ================================================================== #
#  2. Load Word2Vec                                                    #
# ================================================================== #

def load_word2vec(path: str) -> Word2Vec:
    """Load a previously saved Word2Vec model.

    Args:
        path: Path to the saved ``.model`` file.

    Returns:
        The loaded :class:`gensim.models.Word2Vec` model.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(f"Word2Vec model not found: {path}")
    model = Word2Vec.load(path)
    logger.info(
        "Word2Vec loaded from %s: vocab=%d, dim=%d",
        path,
        len(model.wv),
        model.wv.vector_size,
    )
    return model


# ================================================================== #
#  3. Build Embedding Matrix                                           #
# ================================================================== #

def build_embedding_matrix(
    vocab: "Vocabulary",
    word2vec_model: Word2Vec,
    embedding_dim: int,
) -> torch.Tensor:
    """Build a PyTorch embedding matrix aligned with *vocab*.

    For each token in the vocabulary:
    * If the token exists in the Word2Vec model, use the pretrained
      vector.
    * Otherwise, initialise with a random normal vector
      (mean=0, std=0.05).

    The ``<PAD>`` row (index 0) is always initialised to zeros.

    Args:
        vocab: The project :class:`~ner.dataset.Vocabulary`.
        word2vec_model: A trained gensim Word2Vec model.
        embedding_dim: Expected embedding dimensionality.

    Returns:
        A ``FloatTensor`` of shape ``(vocab_size, embedding_dim)``.

    Raises:
        ValueError: If *embedding_dim* does not match the Word2Vec
            model's vector size.

    Example::

        >>> matrix = build_embedding_matrix(vocab, w2v, 300)
        >>> matrix.shape
        torch.Size([10228, 300])
    """
    w2v_dim = word2vec_model.wv.vector_size
    if w2v_dim != embedding_dim:
        raise ValueError(
            f"Embedding dim mismatch: requested {embedding_dim}, "
            f"but Word2Vec model has {w2v_dim}"
        )

    vocab_size = len(vocab)

    # Initialise with small random normals                 (V, D)
    matrix = torch.randn(vocab_size, embedding_dim) * 0.05

    # Zero out the PAD row                                 (D,)
    matrix[0] = torch.zeros(embedding_dim)

    hit = 0
    miss = 0
    wv = word2vec_model.wv

    for token, idx in vocab.token_to_id.items():
        if token in wv:
            matrix[idx] = torch.from_numpy(
                wv[token].copy()
            )                                               # (D,)
            hit += 1
        else:
            miss += 1

    coverage = hit / vocab_size * 100 if vocab_size > 0 else 0.0
    logger.info(
        "Embedding matrix: shape=%s, hit=%d, miss=%d, coverage=%.1f%%",
        tuple(matrix.shape),
        hit,
        miss,
        coverage,
    )

    return matrix                                           # (V, D)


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

    # Ensure project root is on sys.path
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, base_dir)

    from ner.dataset import Vocabulary, build_label_maps, load_conll

    data_dir = os.path.join(base_dir, "data")
    train_sentences = load_conll(os.path.join(data_dir, "train.tsv"))
    vocab = Vocabulary.build_from_sentences(train_sentences)

    # ---- Train Word2Vec ---- #
    token_lists: List[List[str]] = [toks for toks, _ in train_sentences]

    embedding_dim = 300
    w2v = train_word2vec(
        token_lists,
        embedding_dim=embedding_dim,
        epochs=5,
    )

    # ---- Build matrix ---- #
    matrix = build_embedding_matrix(vocab, w2v, embedding_dim)

    logger.info("Matrix shape     : %s", matrix.shape)
    logger.info("Matrix dtype     : %s", matrix.dtype)
    logger.info("PAD row norm     : %.6f", matrix[0].norm().item())
    logger.info("UNK row norm     : %.6f", matrix[1].norm().item())

    # ---- Verify known token ---- #
    test_token = "cancer"
    if test_token in vocab:
        tid = vocab.get_id(test_token)
        logger.info(
            "Vector for '%s' (id=%d): norm=%.4f, first5=%s",
            test_token,
            tid,
            matrix[tid].norm().item(),
            matrix[tid][:5].tolist(),
        )

    # ---- Save / load round-trip ---- #
    save_path = os.path.join(base_dir, "data", "word2vec.model")
    w2v.save(save_path)
    w2v_loaded = load_word2vec(save_path)
    logger.info("Round-trip vocab size: %d", len(w2v_loaded.wv))

    # ---- Verify nn.Embedding compatibility ---- #
    import torch.nn as nn

    emb_layer = nn.Embedding.from_pretrained(matrix, freeze=False)
    sample_ids = torch.tensor([0, 1, vocab.get_id("the")])
    output = emb_layer(sample_ids)                          # (3, D)
    logger.info("nn.Embedding output shape: %s", output.shape)

    logger.info("=== embeddings.py smoke test passed ===")
