# PHASE 1 — DATA PIPELINE (continued)

## Low-Level Design (Step 2): Embedding Preparation & BERT Token Alignment

**Status:**  Implemented & Tested

------------------------------------------------------------------------

## Overview

```
data/train.tsv  (CoNLL TSV — from Step 1)
        
        
                              
                              
ner/tokenizer_utils.py   ner/embeddings.py
  (BERT subword align)     (Word2Vec training)
                              
                              
NERDataset(use_bert=True)  build_embedding_matrix()
                              
                              
  DataLoader                 nn.Embedding.from_pretrained()
  {input_ids,                  (V, D) FloatTensor
   labels,
   attention_mask,
   lengths,
   word_ids}
```

This step extends the Step 1 pipeline with two parallel embedding
paths required by the **BERT + Word2Vec + LSTM + FusionAtt + CRF**
architecture:

1. **BERT subword tokenization** with word-to-subword label alignment
2. **Word2Vec embedding matrix** trained on corpus tokens

------------------------------------------------------------------------

## 1. BERT Tokenizer Alignment — `ner/tokenizer_utils.py`

**285 lines** | Model: `bert-base-uncased` | Vocab: 30,522 subword tokens

### Purpose

BERT uses WordPiece tokenization, so a single word like `"Huntington"`
may split into `["hunt", "##ington"]`.  This module maps word-level
BIO labels to subword-level labels while preserving entity boundaries.

### Pipeline

```
Word tokens:  ["Huntington", "disease", "is", "rare"]
Word labels:  ["B-Disease",  "I-Disease","O",  "O"  ]
                    
                    
        tokenizer(tokens, is_split_into_words=True)
                    
                    
Subwords:     [CLS]  hunt  ##ington  disease  is  rare  [SEP]
word_ids:     None    0       0        1      2    3    None
                    
                    
              align_labels_with_bert()
                    
                    
Aligned IDs:  -100   1       2        2      0    0   -100
              skip  B-Dis  I-Dis    I-Dis    O    O   skip
```

### Label Alignment Rules

| Subword position            | Assigned label                                |
|-----------------------------|-----------------------------------------------|
| `[CLS]` / `[SEP]` / PAD    | `-100` (ignored by loss)                      |
| First subword of a word     | Original word-level label                     |
| Continuation subword        | `I-XXX` form (`B-Disease`  `I-Disease`)      |

The continuation rule ensures that `B-Disease` appears only on the
**first** subword of an entity, with all subsequent subwords
(including subwords of the same first word) using `I-Disease`.

### Functions

| Function                   | Signature                                                                  | Returns                                |
|----------------------------|----------------------------------------------------------------------------|----------------------------------------|
| `load_bert_tokenizer`      | `(model_name: str = "bert-base-uncased") -> PreTrainedTokenizerFast`      | Fast BERT tokenizer (required for `word_ids()`) |
| `_continuation_label`      | `(label: str) -> str`                                                      | `B-XXX`  `I-XXX`; all else unchanged  |
| `align_labels_with_bert`   | `(tokens, labels, tokenizer, label_to_id, max_length) -> Dict`           | Single-sentence aligned dict            |
| `align_batch`              | `(sentences, tokenizer, label_to_id, max_length) -> List[Dict]`          | Batch of aligned dicts                  |

### `align_labels_with_bert` Return Dict

```python
{
    "input_ids":      LongTensor,           # shape: (S,)  subword IDs
    "attention_mask": LongTensor,           # shape: (S,)  1=real, 0=pad
    "labels":         LongTensor,           # shape: (S,)  aligned label IDs (-100 for specials)
    "word_ids":       List[Optional[int]],  # length: S    maps subword  word index (None for specials)
}
```

Where `S` = subword sequence length including `[CLS]` and `[SEP]`.

### Constants

```python
IGNORE_LABEL_ID: int = -100
DEFAULT_BERT_MODEL: str = "bert-base-uncased"
```

------------------------------------------------------------------------

## 2. Word2Vec Embeddings — `ner/embeddings.py`

**294 lines** | Algorithm: Skip-gram (`sg=1`) | Dimensionality: 300

### Purpose

Train word-level embeddings on corpus tokens for the
**Word2Vec  LSTM** path of the fusion architecture.  Produces a
PyTorch-compatible embedding matrix aligned with the project
`Vocabulary`.

### Pipeline

```
train_sentences = load_conll("data/train.tsv")
        
        
token_lists = [toks for toks, _ in train_sentences]
        
        
train_word2vec(token_lists, embedding_dim=300)
        
        
gensim Word2Vec model  (saved to data/word2vec.model)
        
        
build_embedding_matrix(vocab, w2v_model, embedding_dim=300)
        
        
FloatTensor  shape (V, D) = (10228, 300)
        
        
nn.Embedding.from_pretrained(matrix, freeze=False, padding_idx=0)
```

### Training Configuration

| Parameter       | Value       | Rationale                                       |
|-----------------|-------------|-------------------------------------------------|
| Algorithm       | Skip-gram   | Better on small corpora than CBOW               |
| `vector_size`   | 300         | Standard NER embedding dimension                |
| `window`        | 5           | Context window                                  |
| `min_count`     | 1           | Keep all tokens (small biomedical corpus)       |
| `epochs`        | 10          | Default gensim training epochs                  |
| `seed`          | 42          | Reproducibility                                 |

### Embedding Matrix Construction

| Row             | Initialization                                  |
|-----------------|------------------------------------------------|
| `<PAD>` (id=0)  | **All zeros** — no gradient signal from padding |
| `<UNK>` (id=1)  | Random normal (mean=0, std=0.05)                |
| Known tokens    | Pretrained Word2Vec vector                       |
| Unknown tokens  | Random normal (mean=0, std=0.05)                |

### Functions

| Function                 | Signature                                                               | Returns                             |
|--------------------------|-------------------------------------------------------------------------|-------------------------------------|
| `train_word2vec`         | `(sentences, embedding_dim, window, min_count, ...) -> Word2Vec`       | Trained gensim model                |
| `load_word2vec`          | `(path: str) -> Word2Vec`                                               | Loaded gensim model                 |
| `build_embedding_matrix` | `(vocab, word2vec_model, embedding_dim) -> FloatTensor`                | `(V, D)` tensor                     |

### Circular Import Handling

`embeddings.py` imports `Vocabulary` only under `TYPE_CHECKING` to
avoid circular dependency at runtime:

```python
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ner.dataset import Vocabulary
```

Runtime type annotation uses string literal `"Vocabulary"`.

### Statistics (NCBI Corpus)

| Metric              | Value          |
|---------------------|----------------|
| Training sentences  | 5,958          |
| Word types trained  | 10,226         |
| Vocabulary size     | 10,228         |
| Pretrained hits     | 10,226         |
| Misses              | 2 (`<PAD>`, `<UNK>`) |
| Coverage            | ~100%          |
| Matrix shape        | `(10228, 300)` |
| PAD row norm        | 0.000000       |

------------------------------------------------------------------------

## 3. Updated NERDataset — `ner/dataset.py`

**707 lines** (updated from 542 in Step 1)

### Dual-Mode Architecture

The `NERDataset` class now supports two tokenization modes via the
`use_bert` flag, dispatching to separate internal methods:

```
NERDataset.__getitem__(idx)
        
         use_bert=False  _getitem_word(idx)    [Step 1 behavior]
                                 vocab.get_id()
                                 returns: {input_ids, labels, attention_mask, length}
        
         use_bert=True   _getitem_bert(idx)    [Step 2 behavior]
                                  align_labels_with_bert()
                                  returns: {input_ids, labels, attention_mask, length, word_ids}
```

### Constructor (Updated)

```python
NERDataset(
    sentences: List[Tuple[List[str], List[str]]],
    vocab: Vocabulary,
    label_to_id: Dict[str, int],
    max_length: Optional[int] = None,
    use_bert: bool = False,         # NEW — enables BERT subword mode
    tokenizer: Optional[Any] = None, # NEW — required when use_bert=True
)
```

Raises `ValueError` if `use_bert=True` but no tokenizer provided.

### Mode Comparison

| Feature                | Word-level (`use_bert=False`)        | BERT subword (`use_bert=True`)                     |
|------------------------|--------------------------------------|----------------------------------------------------|
| Tokenization           | Project `Vocabulary`                 | BERT WordPiece                                      |
| `input_ids` range      | `[0, 10228)` (project vocab)        | `[0, 30522)` (BERT vocab)                          |
| Sequence length        | Word count `W`                       | Subword count `S` (incl. `[CLS]`/`[SEP]`)          |
| `word_ids` key         | **Not present**                      | `List[Optional[int]]` — subwordword mapping        |
| Sample shape           | `(W,)` per tensor                    | `(S,)` per tensor                                   |
| Label padding          | -100                                 | -100                                                |
| Special token labels   | N/A                                  | -100 for `[CLS]`, `[SEP]`                          |

### `__getitem__` Return Dict

**Word-level mode:**
```python
{
    "input_ids":      LongTensor,   # (W,)
    "labels":         LongTensor,   # (W,)
    "attention_mask": LongTensor,   # (W,)  all 1s
    "length":         int,          # W
}
```

**BERT subword mode:**
```python
{
    "input_ids":      LongTensor,           # (S,)
    "labels":         LongTensor,           # (S,)  -100 for [CLS]/[SEP]
    "attention_mask": LongTensor,           # (S,)
    "length":         int,                  # S
    "word_ids":       List[Optional[int]],  # length S
}
```

------------------------------------------------------------------------

## 4. Updated Collation — `collate_fn` & `make_collate_fn`

### `collate_fn` (Updated)

Now propagates `word_ids` when present (BERT mode):

```python
def collate_fn(
    batch: List[Dict[str, Any]],
    pad_token_id: int = Vocabulary.PAD_ID,  # 0
    pad_label_id: int = -100,
) -> Dict[str, Any]
```

**Batch output (word-level):**
```python
{
    "input_ids":      LongTensor,   # (B, max_len)  padded with 0
    "labels":         LongTensor,   # (B, max_len)  padded with -100
    "attention_mask": LongTensor,   # (B, max_len)  1=real, 0=pad
    "lengths":        LongTensor,   # (B,)
}
```

**Batch output (BERT subword):**
```python
{
    "input_ids":      LongTensor,                   # (B, max_len)
    "labels":         LongTensor,                   # (B, max_len)
    "attention_mask": LongTensor,                   # (B, max_len)
    "lengths":        LongTensor,                   # (B,)
    "word_ids":       List[List[Optional[int]]],    # B lists (NOT a tensor)
}
```

`word_ids` is kept as a list of lists (not padded into a tensor)
because it contains `None` values for special tokens.

### `make_collate_fn` (New)

Factory for creating a collate function with a custom pad token ID:

```python
def make_collate_fn(
    pad_token_id: int = Vocabulary.PAD_ID,
    pad_label_id: int = -100,
) -> Callable
```

Returns a `functools.partial(collate_fn, pad_token_id=..., pad_label_id=...)`.

Used by `build_dataloader()` in BERT mode to ensure `input_ids`
padding uses the BERT tokenizer's pad token ID.

------------------------------------------------------------------------

## 5. Updated `build_dataloader` (Convenience Builder)

```python
def build_dataloader(
    path: str,
    vocab: Vocabulary,
    label_to_id: Dict[str, int],
    batch_size: int = 32,
    shuffle: bool = False,
    max_length: Optional[int] = None,
    num_workers: int = 0,
    use_bert: bool = False,         # NEW
    tokenizer: Optional[Any] = None, # NEW
) -> torch.utils.data.DataLoader
```

Collation selection logic:
```python
if use_bert and tokenizer is not None:
    _collate = make_collate_fn(pad_token_id=tokenizer.pad_token_id)
else:
    _collate = collate_fn  # uses Vocabulary.PAD_ID (0)
```

------------------------------------------------------------------------

## 6. Dependencies — `requirements.txt`

```
torch>=2.0.0
transformers>=4.40.0
gensim>=4.3.0
```

Installed versions:
| Package        | Version         |
|----------------|-----------------|
| `torch`        | 2.10.0+cpu      |
| `transformers`  | 5.1.0           |
| `gensim`       | 4.4.0           |

------------------------------------------------------------------------

## 7. End-to-End Data Flow (Both Modes)

### Word-Level Path (LSTM input)

```python
# 1. Load & build maps (unchanged from Step 1)
train_sentences = load_conll("data/train.tsv")
vocab = Vocabulary.build_from_sentences(train_sentences)
label_to_id, id_to_label = build_label_maps(train_sentences)

# 2. Train Word2Vec & build embedding matrix
from ner.embeddings import train_word2vec, build_embedding_matrix
token_lists = [toks for toks, _ in train_sentences]
w2v = train_word2vec(token_lists, embedding_dim=300)
matrix = build_embedding_matrix(vocab, w2v, 300)         # (10228, 300)
embedding = nn.Embedding.from_pretrained(matrix, freeze=False, padding_idx=0)

# 3. Word-level dataset
train_ds = NERDataset(train_sentences, vocab, label_to_id)
loader = DataLoader(train_ds, batch_size=24, collate_fn=collate_fn)

for batch in loader:
    ids = batch["input_ids"]          # (B, W_max)
    emb = embedding(ids)              # (B, W_max, 300)   feed to LSTM
```

### BERT Subword Path

```python
# 1. Load tokenizer
from ner.tokenizer_utils import load_bert_tokenizer
tokenizer = load_bert_tokenizer()     # bert-base-uncased, vocab=30522

# 2. BERT subword dataset
bert_ds = NERDataset(
    train_sentences, vocab, label_to_id,
    use_bert=True, tokenizer=tokenizer,
)
bert_loader = DataLoader(bert_ds, batch_size=24, collate_fn=collate_fn)

for batch in bert_loader:
    ids   = batch["input_ids"]        # (B, S_max)   feed to BERT model
    masks = batch["attention_mask"]   # (B, S_max)
    labs  = batch["labels"]           # (B, S_max)  -100 at [CLS]/[SEP]/PAD
    wids  = batch["word_ids"]         # List[List[Optional[int]]]
```

------------------------------------------------------------------------

## 8. Smoke Test Results

### tokenizer_utils.py

```
Single sentence alignment:
  Word tokens  : ['Identification', 'of', 'APC2', ',', 'a', ...]
  Word labels  : ['O', 'O', 'B-Disease', 'O', 'O', ...]
  input_ids    : shape=torch.Size([21])
  labels       : shape=torch.Size([21])
  attn_mask    : shape=torch.Size([21])

Subword alignment detail:
   0  [CLS]                 label_id=-100  label=IGNORE  word_id=None
   1  identification        label_id=   0  label=O       word_id=0
   2  of                    label_id=   0  label=O       word_id=1
   3  ap                    label_id=   1  label=B-Dis   word_id=2
   4  ##c                   label_id=   2  label=I-Dis   word_id=2
   5  ##2                   label_id=   2  label=I-Dis   word_id=2
   ...
  20  [SEP]                 label_id=-100  label=IGNORE  word_id=None
```

### embeddings.py

```
Word2Vec trained   : vocab_size=10226, embedding_dim=300
Embedding matrix   : shape=(10228, 300), hit=10226, miss=2, coverage=100.0%
PAD row norm       : 0.000000
UNK row norm       : 0.255016
nn.Embedding output: shape=torch.Size([3, 300])
```

### dataset.py (Word-Level Mode)

```
Vocabulary size   : 10,228
Label set         : {O: 0, B-Disease: 1, I-Disease: 2}

Word sample 0:
  keys           : ['input_ids', 'labels', 'attention_mask', 'length']
  input_ids      : shape=torch.Size([13])
  labels         : shape=torch.Size([13])
  attention_mask : shape=torch.Size([13])
  length         : 13

Word batch (B=4):
  input_ids      : shape=torch.Size([4, 30])
  labels         : shape=torch.Size([4, 30])
  attention_mask : shape=torch.Size([4, 30])
  lengths        : tensor([13, 9, 29, 30])
  word_ids       : NOT present 
```

### dataset.py (BERT Subword Mode)

```
BERT sample 0:
  keys           : ['input_ids', 'labels', 'attention_mask', 'length', 'word_ids']
  input_ids      : shape=torch.Size([21])
  labels         : shape=torch.Size([21])
  attention_mask : shape=torch.Size([21])
  length         : 21
  word_ids len   : 21

BERT batch (B=4):
  input_ids      : shape=torch.Size([4, 45])
  labels         : shape=torch.Size([4, 45])
  attention_mask : shape=torch.Size([4, 45])
  lengths        : tensor([21, 13, 44, 45])
  word_ids count : 4 
```

------------------------------------------------------------------------

## 9. Project Structure (After Step 2)

```
project/
 data/
   train.tsv                   # 5,958 sentences (CoNLL TSV)
   dev.tsv                     # 963 sentences
   test.tsv                    # 986 sentences
   word2vec.model              # Trained gensim Skip-gram model
 
 preprocessing/
   __init__.py
   ncbi_to_conll.py            # PubTator  CoNLL converter  (278 lines)
 
 ner/
   __init__.py
   dataset.py                  # Data pipeline — dual-mode    (707 lines)
   tokenizer_utils.py          # BERT subword alignment       (285 lines)
   embeddings.py               # Word2Vec + embedding matrix  (294 lines)
 
 NCBItrainset_corpus.txt        # Raw PubTator (593 docs)
 NCBIdevelopset_corpus.txt      # Raw PubTator (100 docs)
 NCBItestset_corpus.txt         # Raw PubTator (100 docs)
 requirements.txt               # torch, transformers, gensim
 LLD.MD
 lld-step1.md
 lld-step2.md                   #  this document
```

------------------------------------------------------------------------

## 10. Changes from Step 1

| Component                   | Step 1                                   | Step 2                                                  |
|-----------------------------|------------------------------------------|---------------------------------------------------------|
| `ner/dataset.py`            | 542 lines, word-level only               | 707 lines, dual-mode (`use_bert` flag)                  |
| `NERDataset.__init__`       | 4 params                                 | 6 params (+`use_bert`, +`tokenizer`)                    |
| `NERDataset.__getitem__`    | Single path                              | Dispatches to `_getitem_word` / `_getitem_bert`         |
| `collate_fn`                | Returns 4 keys                           | Returns 5 keys (+`word_ids` in BERT mode)               |
| `make_collate_fn`           | Did not exist                            | New factory (custom `pad_token_id`)                     |
| `build_dataloader`          | 7 params                                 | 9 params (+`use_bert`, +`tokenizer`)                    |
| `ner/tokenizer_utils.py`    | Did not exist                            | New module (285 lines)                                  |
| `ner/embeddings.py`         | Did not exist                            | New module (294 lines)                                  |
| `requirements.txt`          | Did not exist                            | Created (`torch`, `transformers`, `gensim`)             |
| `data/word2vec.model`       | Did not exist                            | Trained gensim model                                    |

------------------------------------------------------------------------

## 11. Design Decisions

| Decision                                     | Rationale                                                                       |
|----------------------------------------------|---------------------------------------------------------------------------------|
| `use_bert` flag on NERDataset                 | Clean separation; word-level and BERT modes share the same `collate_fn`         |
| Deferred import of `align_labels_with_bert`   | Inside `_getitem_bert` to avoid importing transformers when not needed           |
| `TYPE_CHECKING` guard in embeddings.py        | Prevents circular `ner.dataset  ner.embeddings` import at runtime              |
| `word_ids` as list-of-lists (not tensor)      | Contains `None` values for special tokens; cannot be a regular LongTensor       |
| `make_collate_fn` via `functools.partial`     | Keeps `collate_fn` signature clean; BERT pad token ID injected at DataLoader level |
| BERT continuation subwords  `I-XXX`          | Standard NER practice; `B-` only on the first subword of an entity              |
| PAD row = all zeros                           | Standard embedding practice; prevents gradient signal from padding positions    |
| Skip-gram over CBOW                           | Better performance on smaller specialised corpora (biomedical domain)           |
| `min_count=1` for Word2Vec                    | Small corpus; keep all tokens to maximise embedding coverage                    |
| PEP 8, type hints, logging                    | Production-quality code standard (no print statements)                          |

------------------------------------------------------------------------

End of Step 2 LLD
