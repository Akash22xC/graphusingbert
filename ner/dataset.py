"""NER Data Pipeline: CoNLL loader, vocabulary, dataset and collation.

This module provides a complete data-loading pipeline for token-level
Named Entity Recognition on CoNLL-formatted TSV files.

Architecture
------------
::

    CoNLL TSV file
         |
         v
    load_conll()          -> List[(tokens, labels)]
         |
         v
    Vocabulary / LabelMap -> token_to_id, label_to_id
         |
         v
    NERDataset            -> PyTorch Dataset  (input_ids, labels, mask, len)
         |                   mode: word-level (default) or BERT subword
         v
    collate_fn()          -> padded batched tensors

Supports two modes:
* **Word-level** (``use_bert=False``) -- original Step 1 pipeline.
* **BERT subword** (``use_bert=True``) -- subword tokenization with
  aligned labels via :mod:`ner.tokenizer_utils`.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

# ------------------------------------------------------------------ #
# Logging                                                              #
# ------------------------------------------------------------------ #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ================================================================== #
#  1. CoNLL Loader                                                     #
# ================================================================== #

def load_conll(path: str) -> List[Tuple[List[str], List[str]]]:
    """Load a CoNLL-formatted TSV file into sentence-level pairs.

    Expected format (one token per line, blank line = sentence boundary)::

        Aspirin   B-Chemical
        treats    O
        fever     B-Disease

    Args:
        path: Absolute or relative path to the ``.tsv`` file.

    Returns:
        A list of ``(tokens, labels)`` tuples where both elements are
        lists of strings with equal length.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If a non-blank line does not contain a tab separator.
    """
    filepath = Path(path)
    if not filepath.is_file():
        raise FileNotFoundError(f"CoNLL file not found: {path}")

    sentences: List[Tuple[List[str], List[str]]] = []
    tokens: List[str] = []
    labels: List[str] = []

    with open(filepath, "r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\n")

            # Blank line -> sentence boundary
            if not line.strip():
                if tokens:
                    sentences.append((tokens, labels))
                    tokens = []
                    labels = []
                continue

            parts = line.split("\t")
            if len(parts) < 2:
                raise ValueError(
                    f"Malformed line {line_no} in {path}: {line!r}"
                )
            tokens.append(parts[0])
            labels.append(parts[1])

    # Handle file that does not end with a blank line
    if tokens:
        sentences.append((tokens, labels))

    logger.info(
        "Loaded %d sentences from %s",
        len(sentences),
        path,
    )
    return sentences


# ================================================================== #
#  2. Vocabulary                                                       #
# ================================================================== #

class Vocabulary:
    """Bidirectional mapping between string tokens and integer IDs.

    Special tokens
    --------------
    * ``<PAD>`` (id 0) -- padding token
    * ``<UNK>`` (id 1) -- unknown / out-of-vocabulary token

    Attributes:
        token_to_id: Mapping from token string to integer ID.
        id_to_token: Mapping from integer ID to token string.
    """

    PAD_TOKEN: str = "<PAD>"
    UNK_TOKEN: str = "<UNK>"
    PAD_ID: int = 0
    UNK_ID: int = 1

    def __init__(self) -> None:
        self.token_to_id: Dict[str, int] = {
            self.PAD_TOKEN: self.PAD_ID,
            self.UNK_TOKEN: self.UNK_ID,
        }
        self.id_to_token: Dict[int, str] = {
            self.PAD_ID: self.PAD_TOKEN,
            self.UNK_ID: self.UNK_TOKEN,
        }

    # -------------------------------------------------------------- #
    # Mutators                                                         #
    # -------------------------------------------------------------- #

    def add_token(self, token: str) -> int:
        """Add *token* to the vocabulary if absent and return its ID.

        Args:
            token: The token string to register.

        Returns:
            Integer ID assigned to *token*.
        """
        if token not in self.token_to_id:
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token
        return self.token_to_id[token]

    # -------------------------------------------------------------- #
    # Lookups                                                          #
    # -------------------------------------------------------------- #

    def get_id(self, token: str) -> int:
        """Return the ID for *token*, falling back to ``<UNK>`` ID.

        Args:
            token: The token to look up.

        Returns:
            Integer ID (``UNK_ID`` when the token is unseen).
        """
        return self.token_to_id.get(token, self.UNK_ID)

    def get_token(self, idx: int) -> str:
        """Return the token for integer *idx*.

        Args:
            idx: Integer ID.

        Returns:
            Token string (``<UNK>`` when *idx* is unknown).
        """
        return self.id_to_token.get(idx, self.UNK_TOKEN)

    def __len__(self) -> int:
        return len(self.token_to_id)

    def __contains__(self, token: str) -> bool:
        return token in self.token_to_id

    def __repr__(self) -> str:
        return f"Vocabulary(size={len(self)})"

    # -------------------------------------------------------------- #
    # Factory                                                          #
    # -------------------------------------------------------------- #

    @classmethod
    def build_from_sentences(
        cls,
        sentences: Sequence[Tuple[List[str], List[str]]],
        min_freq: int = 1,
    ) -> "Vocabulary":
        """Build a vocabulary from a list of (tokens, labels) pairs.

        Args:
            sentences: Training sentences produced by :func:`load_conll`.
            min_freq: Minimum frequency for a token to be included.
                      Defaults to ``1`` (keep everything).

        Returns:
            A populated :class:`Vocabulary` instance.
        """
        freq: Dict[str, int] = {}
        for tokens, _ in sentences:
            for tok in tokens:
                freq[tok] = freq.get(tok, 0) + 1

        vocab = cls()
        for tok, count in sorted(freq.items()):
            if count >= min_freq:
                vocab.add_token(tok)

        logger.info(
            "Built vocabulary: %d tokens (min_freq=%d)",
            len(vocab),
            min_freq,
        )
        return vocab


# ================================================================== #
#  3. Label Mapping                                                    #
# ================================================================== #

def build_label_maps(
    sentences: Sequence[Tuple[List[str], List[str]]],
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Derive label-to-id and id-to-label maps from training data.

    The ``O`` label is always assigned ID 0 for convenience.

    Args:
        sentences: Training sentences produced by :func:`load_conll`.

    Returns:
        A ``(label_to_id, id_to_label)`` tuple.
    """
    unique_labels: set[str] = set()
    for _, labels in sentences:
        unique_labels.update(labels)

    # Ensure "O" is always id 0
    sorted_labels = sorted(unique_labels - {"O"})
    label_to_id: Dict[str, int] = {"O": 0}
    for lbl in sorted_labels:
        label_to_id[lbl] = len(label_to_id)

    id_to_label: Dict[int, str] = {v: k for k, v in label_to_id.items()}

    logger.info(
        "Label map (%d labels): %s",
        len(label_to_id),
        label_to_id,
    )
    return label_to_id, id_to_label


# ================================================================== #
#  4. PyTorch Dataset                                                  #
# ================================================================== #

class NERDataset(Dataset):
    """PyTorch dataset for token-level NER.

    Supports two modes controlled by ``use_bert``:

    **Word-level mode** (``use_bert=False``, default):
        Uses the project :class:`Vocabulary` to map tokens to IDs.
        Returns tensors at word granularity.

    **BERT subword mode** (``use_bert=True``):
        Uses a BERT tokenizer to produce subword tokens and aligns
        BIO labels across subword pieces via
        :func:`~ner.tokenizer_utils.align_labels_with_bert`.
        Returns tensors at subword granularity.

    Each item returns a dict with:

    * ``input_ids``      -- ``LongTensor``  shape ``(seq_len,)``
    * ``labels``         -- ``LongTensor``  shape ``(seq_len,)``
    * ``attention_mask`` -- ``LongTensor``  shape ``(seq_len,)``
    * ``length``         -- ``int`` (unpadded length)
    * ``word_ids``       -- ``List[Optional[int]]`` (BERT mode only)

    In BERT mode ``seq_len`` is the *subword* sequence length
    (including ``[CLS]`` and ``[SEP]``).

    Args:
        sentences: Sentence pairs from :func:`load_conll`.
        vocab: A :class:`Vocabulary` instance (used in word-level mode).
        label_to_id: Mapping from label string to integer.
        max_length: Optional hard cap on sequence length.
        use_bert: If ``True``, enable BERT subword tokenization.
        tokenizer: A **fast** BERT tokenizer.  Required when
            ``use_bert=True``.
    """

    def __init__(
        self,
        sentences: List[Tuple[List[str], List[str]]],
        vocab: Vocabulary,
        label_to_id: Dict[str, int],
        max_length: Optional[int] = None,
        use_bert: bool = False,
        tokenizer: Optional[Any] = None,
    ) -> None:
        self.sentences = sentences
        self.vocab = vocab
        self.label_to_id = label_to_id
        self.max_length = max_length
        self.use_bert = use_bert
        self.tokenizer = tokenizer

        if self.use_bert and self.tokenizer is None:
            raise ValueError(
                "A BERT tokenizer must be provided when use_bert=True"
            )

        mode_str = "BERT-subword" if self.use_bert else "word-level"
        logger.info(
            "NERDataset created: %d sentences, vocab=%d, labels=%d, "
            "max_length=%s, mode=%s",
            len(self.sentences),
            len(self.vocab),
            len(self.label_to_id),
            self.max_length,
            mode_str,
        )

    # -------------------------------------------------------------- #

    def __len__(self) -> int:
        return len(self.sentences)

    def _getitem_word(self, idx: int) -> Dict[str, Any]:
        """Word-level encoding (original Step 1 behavior).

        Returns:
            Dict with ``input_ids``, ``labels``, ``attention_mask``,
            ``length``.
        """
        tokens, labels = self.sentences[idx]

        # Truncate if max_length is specified
        if self.max_length is not None:
            tokens = tokens[: self.max_length]
            labels = labels[: self.max_length]

        length = len(tokens)

        # Map tokens -> IDs                               shape: (W,)
        input_ids = torch.tensor(
            [self.vocab.get_id(t) for t in tokens],
            dtype=torch.long,
        )

        # Map labels -> IDs                               shape: (W,)
        label_ids = torch.tensor(
            [self.label_to_id.get(l, 0) for l in labels],
            dtype=torch.long,
        )

        # Attention mask (all ones, no padding yet)       shape: (W,)
        attention_mask = torch.ones(length, dtype=torch.long)

        return {
            "input_ids": input_ids,
            "labels": label_ids,
            "attention_mask": attention_mask,
            "length": length,
        }

    def _getitem_bert(self, idx: int) -> Dict[str, Any]:
        """BERT mode with dual-stream support (Step 5).

        Returns BOTH word-level and subword-level tokenizations
        to enable true dual-stream fusion:
        - word_input_ids: for Word2Vec + BiLSTM path
        - subword_input_ids: for BERT path

        Uses :func:`~ner.tokenizer_utils.align_labels_with_bert`
        to produce subword-aligned tensors.

        Returns:
            Dict with:
            - ``word_input_ids``: (W,) word-level vocab IDs
            - ``subword_input_ids``: (S,) BERT subword IDs  
            - ``labels``: (W,) word-level BIO labels
            - ``attention_mask``: (S,) subword attention mask
            - ``word_length``: W (number of words)
            - ``subword_length``: S (number of subwords)
            - ``word_ids``: List[Optional[int]] mapping subwords->words
        """
        from ner.tokenizer_utils import align_labels_with_bert

        tokens, labels = self.sentences[idx]

        # ============================================================ #
        # Word-level tokenization (for LSTM path)                     #
        # ============================================================ #
        word_input_ids = torch.tensor(
            [self.vocab.get_id(t) for t in tokens],
            dtype=torch.long,
        )                                                     # (W,)

        word_labels = torch.tensor(
            [self.label_to_id.get(l, 0) for l in labels],
            dtype=torch.long,
        )                                                     # (W,)

        word_length = len(tokens)                            # W

        # ============================================================ #
        # Subword-level tokenization (for BERT path)                  #
        # ============================================================ #
        bert_result = align_labels_with_bert(
            tokens=tokens,
            labels=labels,
            tokenizer=self.tokenizer,
            label_to_id=self.label_to_id,
            max_length=self.max_length,
        )

        subword_input_ids = bert_result["input_ids"]         # (S,)
        subword_attention_mask = bert_result["attention_mask"]  # (S,)
        subword_length = subword_input_ids.shape[0]          # S
        word_ids = bert_result["word_ids"]                    # List[Optional[int]]

        # ============================================================ #
        # Return dual-stream batch                                     #
        # ============================================================ #
        return {
            # Word-level (for LSTM)
            "word_input_ids": word_input_ids,                # (W,)
            "labels": word_labels,                            # (W,) word-level!
            "word_length": word_length,                       # scalar

            # Subword-level (for BERT)
            "subword_input_ids": subword_input_ids,          # (S,)
            "attention_mask": subword_attention_mask,         # (S,)
            "subword_length": subword_length,                 # scalar
            "word_ids": word_ids,                             # List[Optional[int]]
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Return a single encoded sample.

        Dispatches to :meth:`_getitem_word` or :meth:`_getitem_bert`
        depending on the ``use_bert`` flag.

        Args:
            idx: Sample index.

        Returns:
            Dict with keys ``input_ids``, ``labels``,
            ``attention_mask``, ``length`` (and ``word_ids``
            in BERT mode).
        """
        if self.use_bert:
            return self._getitem_bert(idx)
        return self._getitem_word(idx)


# ================================================================== #
#  5. Collate Function                                                 #
# ================================================================== #

def collate_fn(
    batch: List[Dict[str, Any]],
    pad_token_id: int = Vocabulary.PAD_ID,
    pad_label_id: int = -100,
) -> Dict[str, Any]:
    """Custom collation supporting dual-stream fusion (Step 5).

    Dynamically pads both word-level and subword-level sequences
    to the maximum length in the current batch.

    **Dual-stream mode** (BERT fusion):
    - Pads ``word_input_ids`` to max_word_len
    - Pads ``subword_input_ids`` to max_subword_len
    - Returns both streams in batch dict

    **Word-only mode**:
    - Pads ``input_ids`` to max_len
    - Single-stream behavior preserved

    Args:
        batch: List of dicts from :class:`NERDataset`.
        pad_token_id: ID for padding ``input_ids`` (default 0).
        pad_label_id: ID for padding ``labels`` (default -100).

    Returns:
        Batch dict with padded tensors.

        **Word-only mode:**
            * ``input_ids`` -- (B, max_len)
            * ``labels`` -- (B, max_len)
            * ``attention_mask`` -- (B, max_len)
            * ``lengths`` -- (B,)

        **Dual-stream mode:**
            * ``word_input_ids`` -- (B, W_max)
            * ``subword_input_ids`` -- (B, S_max)
            * ``labels`` -- (B, W_max) word-level!
            * ``attention_mask`` -- (B, S_max)
            * ``word_lengths`` -- (B,)
            * ``subword_lengths`` -- (B,)
            * ``word_ids`` -- List[List[Optional[int]]]
    """
    # Detect mode
    is_dual_stream = "word_input_ids" in batch[0]

    if not is_dual_stream:
        # ============================================================ #
        # Word-only mode (backward compatible)                         #
        # ============================================================ #
        lengths = [sample["length"] for sample in batch]
        max_len = max(lengths)

        input_ids_list = []
        labels_list = []
        attention_mask_list = []

        for sample in batch:
            seq_len = sample["length"]
            pad_len = max_len - seq_len

            # Pad input_ids
            ids = sample["input_ids"]
            padded_ids = torch.cat([ids, torch.full((pad_len,), pad_token_id, dtype=torch.long)])
            input_ids_list.append(padded_ids)

            # Pad labels
            lbls = sample["labels"]
            padded_labels = torch.cat([lbls, torch.full((pad_len,), pad_label_id, dtype=torch.long)])
            labels_list.append(padded_labels)

            # Pad attention_mask
            mask = sample["attention_mask"]
            padded_mask = torch.cat([mask, torch.zeros(pad_len, dtype=torch.long)])
            attention_mask_list.append(padded_mask)

        return {
            "input_ids": torch.stack(input_ids_list),           # (B, max_len)
            "labels": torch.stack(labels_list),                 # (B, max_len)
            "attention_mask": torch.stack(attention_mask_list), # (B, max_len)
            "lengths": torch.tensor(lengths, dtype=torch.long), # (B,)
        }

    else:
        # ============================================================ #
        # Dual-stream mode (Step 5)                                    #
        # ============================================================ #
        word_lengths = [sample["word_length"] for sample in batch]
        subword_lengths = [sample["subword_length"] for sample in batch]

        max_word_len = max(word_lengths)
        max_subword_len = max(subword_lengths)

        word_input_ids_list = []
        subword_input_ids_list = []
        labels_list = []
        attention_mask_list = []
        word_ids_batch = []

        for sample in batch:
            word_len = sample["word_length"]
            subword_len = sample["subword_length"]

            # Pad word_input_ids
            w_ids = sample["word_input_ids"]
            pad_w = max_word_len - word_len
            padded_w_ids = torch.cat([w_ids, torch.full((pad_w,), pad_token_id, dtype=torch.long)])
            word_input_ids_list.append(padded_w_ids)

            # Pad labels (word-level)
            lbls = sample["labels"]
            pad_l = max_word_len - word_len
            padded_labels = torch.cat([lbls, torch.full((pad_l,), pad_label_id, dtype=torch.long)])
            labels_list.append(padded_labels)

            # Pad subword_input_ids
            s_ids = sample["subword_input_ids"]
            pad_s = max_subword_len - subword_len
            padded_s_ids = torch.cat([s_ids, torch.full((pad_s,), pad_token_id, dtype=torch.long)])
            subword_input_ids_list.append(padded_s_ids)

            # Pad attention_mask (subword-level)
            mask = sample["attention_mask"]
            pad_m = max_subword_len - subword_len
            padded_mask = torch.cat([mask, torch.zeros(pad_m, dtype=torch.long)])
            attention_mask_list.append(padded_mask)

            # word_ids (list, not padded to tensor)
            word_ids_batch.append(sample["word_ids"])

        return {
            # Word-level tensors
            "word_input_ids": torch.stack(word_input_ids_list),     # (B, W_max)
            "labels": torch.stack(labels_list),                     # (B, W_max)
            "word_lengths": torch.tensor(word_lengths, dtype=torch.long),  # (B,)

            # Subword-level tensors
            "subword_input_ids": torch.stack(subword_input_ids_list),  # (B, S_max)
            "attention_mask": torch.stack(attention_mask_list),         # (B, S_max)
            "subword_lengths": torch.tensor(subword_lengths, dtype=torch.long),  # (B,)

            # Mapping
            "word_ids": word_ids_batch,  # List[List[Optional[int]]]
        }



def make_collate_fn(
    pad_token_id: int = Vocabulary.PAD_ID,
    pad_label_id: int = -100,
) -> Any:
    """Create a collate function with a custom pad token ID.

    Useful in BERT mode where ``pad_token_id`` should match the
    BERT tokenizer's pad token ID (typically ``0`` for BERT).

    Args:
        pad_token_id: ID used to pad ``input_ids``.
        pad_label_id: ID used to pad ``labels``.

    Returns:
        A ``collate_fn`` partial with the specified padding IDs.
    """
    return functools.partial(
        collate_fn,
        pad_token_id=pad_token_id,
        pad_label_id=pad_label_id,
    )


# ================================================================== #
#  Convenience: end-to-end builder                                     #
# ================================================================== #

def build_dataloader(
    path: str,
    vocab: Vocabulary,
    label_to_id: Dict[str, int],
    batch_size: int = 32,
    shuffle: bool = False,
    max_length: Optional[int] = None,
    num_workers: int = 0,
    use_bert: bool = False,
    tokenizer: Optional[Any] = None,
) -> torch.utils.data.DataLoader:
    """Create a ready-to-iterate DataLoader from a CoNLL TSV file.

    This is a convenience wrapper combining :func:`load_conll`,
    :class:`NERDataset`, and :func:`collate_fn`.

    In BERT mode the collate function uses the BERT tokenizer's
    pad token ID for ``input_ids`` padding.

    Args:
        path: Path to the CoNLL ``.tsv`` file.
        vocab: Pre-built :class:`Vocabulary`.
        label_to_id: Label-to-id mapping.
        batch_size: Batch size (default ``32``).
        shuffle: Whether to shuffle (default ``False``).
        max_length: Optional maximum sequence length.
        num_workers: DataLoader workers (default ``0``).
        use_bert: If ``True``, use BERT subword tokenization.
        tokenizer: BERT tokenizer (required if ``use_bert=True``).

    Returns:
        A :class:`~torch.utils.data.DataLoader` instance.
    """
    sentences = load_conll(path)
    dataset = NERDataset(
        sentences=sentences,
        vocab=vocab,
        label_to_id=label_to_id,
        max_length=max_length,
        use_bert=use_bert,
        tokenizer=tokenizer,
    )

    # Choose appropriate pad token for collation
    if use_bert and tokenizer is not None:
        _collate = make_collate_fn(pad_token_id=tokenizer.pad_token_id)
    else:
        _collate = collate_fn  # uses Vocabulary.PAD_ID (0)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=_collate,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    logger.info(
        "DataLoader ready: %d batches (batch_size=%d, shuffle=%s, "
        "use_bert=%s)",
        len(loader),
        batch_size,
        shuffle,
        use_bert,
    )
    return loader


# ================================================================== #
#  Main (smoke test)                                                   #
# ================================================================== #

if __name__ == "__main__":
    import os

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")

    train_path = os.path.join(data_dir, "train.tsv")
    dev_path = os.path.join(data_dir, "dev.tsv")
    test_path = os.path.join(data_dir, "test.tsv")

    # ============================================================== #
    # WORD-LEVEL MODE (Step 1 -- must still work)                      #
    # ============================================================== #
    logger.info("=" * 60)
    logger.info("WORD-LEVEL MODE TESTS")
    logger.info("=" * 60)

    train_sentences = load_conll(train_path)
    vocab = Vocabulary.build_from_sentences(train_sentences)
    label_to_id, id_to_label = build_label_maps(train_sentences)

    train_ds = NERDataset(train_sentences, vocab, label_to_id)
    dev_ds = NERDataset(load_conll(dev_path), vocab, label_to_id)
    test_ds = NERDataset(load_conll(test_path), vocab, label_to_id)

    sample = train_ds[0]
    logger.info("Word sample 0 keys   : %s", list(sample.keys()))
    logger.info("Word sample 0 input  : shape=%s", sample["input_ids"].shape)
    logger.info("Word sample 0 labels : shape=%s", sample["labels"].shape)
    logger.info("Word sample 0 mask   : shape=%s", sample["attention_mask"].shape)
    logger.info("Word sample 0 length : %d", sample["length"])

    from torch.utils.data import DataLoader

    loader = DataLoader(
        train_ds, batch_size=4, shuffle=False, collate_fn=collate_fn,
    )
    batch = next(iter(loader))
    logger.info("Word batch input_ids      : shape=%s", batch["input_ids"].shape)
    logger.info("Word batch labels         : shape=%s", batch["labels"].shape)
    logger.info("Word batch attention_mask : shape=%s", batch["attention_mask"].shape)
    logger.info("Word batch lengths        : %s", batch["lengths"])
    assert "word_ids" not in batch, "word_ids should NOT be in word-level batch"

    # ============================================================== #
    # BERT SUBWORD MODE (Step 2)                                       #
    # ============================================================== #
    logger.info("=" * 60)
    logger.info("BERT SUBWORD MODE TESTS")
    logger.info("=" * 60)

    from ner.tokenizer_utils import load_bert_tokenizer

    tokenizer = load_bert_tokenizer()

    bert_ds = NERDataset(
        train_sentences, vocab, label_to_id,
        use_bert=True, tokenizer=tokenizer,
    )

    bert_sample = bert_ds[0]
    logger.info("BERT sample 0 keys   : %s", list(bert_sample.keys()))
    logger.info("BERT sample 0 input  : shape=%s", bert_sample["input_ids"].shape)
    logger.info("BERT sample 0 labels : shape=%s", bert_sample["labels"].shape)
    logger.info("BERT sample 0 mask   : shape=%s", bert_sample["attention_mask"].shape)
    logger.info("BERT sample 0 length : %d", bert_sample["length"])
    logger.info("BERT sample 0 word_ids len : %d", len(bert_sample["word_ids"]))

    bert_loader = DataLoader(
        bert_ds, batch_size=4, shuffle=False, collate_fn=collate_fn,
    )
    bert_batch = next(iter(bert_loader))
    logger.info("BERT batch input_ids      : shape=%s", bert_batch["input_ids"].shape)
    logger.info("BERT batch labels         : shape=%s", bert_batch["labels"].shape)
    logger.info("BERT batch attention_mask : shape=%s", bert_batch["attention_mask"].shape)
    logger.info("BERT batch lengths        : %s", bert_batch["lengths"])
    logger.info("BERT batch word_ids count : %d", len(bert_batch["word_ids"]))

    logger.info("=" * 60)
    logger.info("=== All smoke tests passed ===")
