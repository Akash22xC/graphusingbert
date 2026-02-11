# PHASE 1 — DATA PIPELINE

## Low-Level Design (Step 1)

**Status:**  Implemented & Tested

------------------------------------------------------------------------

## Overview

```
NCBItrainset_corpus.txt  (PubTator)
NCBIdevelopset_corpus.txt
NCBItestset_corpus.txt
        
        
 preprocessing/ncbi_to_conll.py
        
        
  data/train.tsv  (CoNLL TSV)
  data/dev.tsv
  data/test.tsv
        
        
  ner/dataset.py
        
        
  DataLoader    {input_ids, labels, attention_mask, lengths}
```

------------------------------------------------------------------------

## 1. Corpus

| Property      | Value                                                  |
|---------------|--------------------------------------------------------|
| Name          | NCBI Disease Corpus                                    |
| Source        | PubMed abstracts (PubTator format)                     |
| Total docs    | 793                                                    |
| Total mentions| 6,892 disease mentions                                 |
| Train split   | 593 docs  5,958 sentences, 129,552 tokens, 5,159 entities |
| Dev split     | 100 docs  963 sentences, 22,783 tokens, 787 entities  |
| Test split    | 100 docs  986 sentences, 23,304 tokens, 960 entities  |
| Encoding      | UTF-8                                                  |

### Raw PubTator Format

```
PMID|t|Title text
PMID|a|Abstract text
PMIDstart_offsetend_offsetmentionentity_typeMeSH/OMIM_ID
```

Entity subtypes in raw data: `SpecificDisease`, `DiseaseClass`,
`CompositeMention`, `Modifier` — all unified to **`Disease`**.

------------------------------------------------------------------------

## 2. Preprocessing — `preprocessing/ncbi_to_conll.py`

Converts PubTator  CoNLL TSV with BIO tagging.

### Pipeline

```
parse_pubtator(path)
      reads .txt, splits on blank lines
      extracts: title, abstract, char-offset annotations
      concatenates: full_text = title + " " + abstract
    
convert_document(full_text, annotations)
    
     _simple_sentence_split(text)
           regex-based: [^.!?]*[.!?]+\s* | [^.!?]+$
           returns: List[(start_char, end_char)]
    
     _tokenize_with_offsets(sentence_text)
           whitespace split  sub-tokenise punctuation
           regex: [A-Za-z0-9\-']+ | [^A-Za-z0-9\-']
           returns: List[(token, start_char, end_char)]
    
     _assign_bio_tags(tokens, annotations)
            overlap check: tok_start < ann_end AND tok_end > ann_start
            first overlapping token  B-Disease
            subsequent tokens      I-Disease
            non-overlapping        O
    
write_conll_tsv(documents, output_path)
    writes: token\tlabel\n  with blank line between sentences
```

### Output Format (CoNLL TSV)

```
A       O
common  O
human   O
skin    B-Disease
tumour  I-Disease
is      O
caused  O

```

Blank line = sentence separator.

### Key Functions

| Function                     | Signature                                              | Returns                            |
|------------------------------|--------------------------------------------------------|------------------------------------|
| `parse_pubtator`             | `(path: str) -> List[Document]`                        | `List[(full_text, annotations)]`   |
| `_simple_sentence_split`     | `(text: str) -> List[Tuple[int, int]]`                 | char-level sentence spans          |
| `_tokenize_with_offsets`     | `(text: str) -> List[Tuple[str, int, int]]`            | `(token, start, end)` per token    |
| `_assign_bio_tags`           | `(tokens, annotations) -> List[str]`                   | BIO label per token                |
| `convert_document`           | `(full_text, annotations) -> List[List[(str, str)]]`   | sentences of `(token, label)`      |
| `write_conll_tsv`            | `(documents, output_path) -> None`                     | writes TSV file                    |

### Type Aliases

```python
Annotation = Tuple[int, int, str]   # (start_char, end_char, entity_type)
Document   = Tuple[str, List[Annotation]]  # (full_text, annotations)
```

------------------------------------------------------------------------

## 3. Data Loading — `ner/dataset.py`

Six components, zero BERT/Word2Vec/HuggingFace dependencies.

### 3a. CoNLL Loader

```python
def load_conll(path: str) -> List[Tuple[List[str], List[str]]]
```

- Reads CoNLL TSV line-by-line
- Blank line  sentence boundary
- Returns: `[(["skin", "tumour", ...], ["B-Disease", "I-Disease", ...]), ...]`
- Raises `FileNotFoundError` / `ValueError` on bad input

### 3b. Vocabulary

```python
class Vocabulary:
    PAD_TOKEN = "<PAD>"   # id = 0
    UNK_TOKEN = "<UNK>"   # id = 1
```

| Method / Property           | Description                                  |
|-----------------------------|----------------------------------------------|
| `add_token(token) -> int`   | Register token, return ID                    |
| `get_id(token) -> int`      | Lookup ID (returns `UNK_ID` if unseen)       |
| `get_token(idx) -> str`     | Reverse lookup                               |
| `__len__() -> int`          | Vocabulary size                               |
| `__contains__(token) -> bool` | Membership test                            |
| `build_from_sentences(sentences, min_freq=1) -> Vocabulary` | Factory (classmethod) |

Built from **train set only**. Size: **10,228 tokens**.

Internal data structures:
```python
self.token_to_id: Dict[str, int]   # {"<PAD>": 0, "<UNK>": 1, "the": 2, ...}
self.id_to_token: Dict[int, str]   # {0: "<PAD>", 1: "<UNK>", 2: "the", ...}
```

### 3c. Label Mapping

```python
def build_label_maps(
    sentences: Sequence[Tuple[List[str], List[str]]]
) -> Tuple[Dict[str, int], Dict[int, str]]
```

Derived from **train set only**. `O` is always ID 0.

| Label     | ID |
|-----------|----|
| `O`       | 0  |
| `B-Disease` | 1 |
| `I-Disease` | 2 |

### 3d. NERDataset (PyTorch)

```python
class NERDataset(torch.utils.data.Dataset)
```

Constructor:
```python
NERDataset(
    sentences: List[Tuple[List[str], List[str]]],
    vocab: Vocabulary,
    label_to_id: Dict[str, int],
    max_length: Optional[int] = None,   # truncate from right if set
)
```

`__getitem__` returns:
```python
{
    "input_ids":      LongTensor,   # shape: (seq_len,)
    "labels":         LongTensor,   # shape: (seq_len,)
    "attention_mask":  LongTensor,  # shape: (seq_len,)  — all 1s (no padding yet)
    "length":         int,          # original token count
}
```

### 3e. Collate Function

```python
def collate_fn(
    batch: List[Dict[str, Any]],
    pad_token_id: int = 0,     # <PAD>
    pad_label_id: int = -100,  # ignored by CrossEntropyLoss & CRF
) -> Dict[str, Any]
```

Returns:
```python
{
    "input_ids":      LongTensor,   # shape: (B, max_len)  — padded with 0
    "labels":         LongTensor,   # shape: (B, max_len)  — padded with -100
    "attention_mask":  LongTensor,  # shape: (B, max_len)  — 1=real, 0=pad
    "lengths":        LongTensor,   # shape: (B,)
}
```

Dynamic padding: `max_len` = longest sequence **in the current batch** (not global).

### 3f. Convenience Builder

```python
def build_dataloader(
    path: str,
    vocab: Vocabulary,
    label_to_id: Dict[str, int],
    batch_size: int = 32,
    shuffle: bool = False,
    max_length: Optional[int] = None,
    num_workers: int = 0,
) -> torch.utils.data.DataLoader
```

Wires `load_conll`  `NERDataset`  `DataLoader(collate_fn=collate_fn)`.
Enables `pin_memory` when CUDA is available.

------------------------------------------------------------------------

## 4. Schema Definition (Phase 1)

### Entity Types

| Label       | Description                                 |
|-------------|---------------------------------------------|
| `Disease`   | Unified from SpecificDisease, DiseaseClass, CompositeMention, Modifier |

### BIO Tag Set

| Tag          | Meaning               | ID  |
|--------------|-----------------------|-----|
| `O`          | Outside any entity    | 0   |
| `B-Disease`  | Begin disease mention | 1   |
| `I-Disease`  | Inside disease mention| 2   |

------------------------------------------------------------------------

## 5. End-to-End Data Flow

```python
# 1. Load
train_sentences = load_conll("data/train.tsv")

# 2. Build maps (train only)
vocab = Vocabulary.build_from_sentences(train_sentences)
label_to_id, id_to_label = build_label_maps(train_sentences)

# 3. Create datasets
train_ds = NERDataset(train_sentences, vocab, label_to_id)
dev_ds   = NERDataset(load_conll("data/dev.tsv"),  vocab, label_to_id)
test_ds  = NERDataset(load_conll("data/test.tsv"), vocab, label_to_id)

# 4. Create data loaders
train_loader = DataLoader(train_ds, batch_size=24, shuffle=True, collate_fn=collate_fn)

# 5. Iterate
for batch in train_loader:
    input_ids      = batch["input_ids"]       # (B, max_len)
    labels         = batch["labels"]          # (B, max_len)
    attention_mask = batch["attention_mask"]   # (B, max_len)
    lengths        = batch["lengths"]         # (B,)
```

------------------------------------------------------------------------

## 6. Smoke Test Results

```
Vocabulary size   : 10,228
Label set         : {O: 0, B-Disease: 1, I-Disease: 2}

Sample[0]:
  input_ids      : shape = torch.Size([13])
  labels         : shape = torch.Size([13])
  attention_mask : shape = torch.Size([13])
  length         : 13

Batch (batch_size=4):
  input_ids      : shape = torch.Size([4, 30])
  labels         : shape = torch.Size([4, 30])
  attention_mask : shape = torch.Size([4, 30])
  lengths        : tensor([13, 9, 29, 30])
```

------------------------------------------------------------------------

## 7. Project Structure (After Phase 1)

```
project/
 data/
    train.tsv                 # 5,958 sentences (CoNLL TSV)
    dev.tsv                   # 963 sentences
    test.tsv                  # 986 sentences
 preprocessing/
    __init__.py
    ncbi_to_conll.py          # PubTator  CoNLL converter (278 lines)
 ner/
    __init__.py
    dataset.py                # Data pipeline (542 lines)
 NCBItrainset_corpus.txt       # Raw PubTator (593 docs)
 NCBIdevelopset_corpus.txt      # Raw PubTator (100 docs)
 NCBItestset_corpus.txt         # Raw PubTator (100 docs)
 LLD.MD
```

------------------------------------------------------------------------

## 8. Constraints & Design Decisions

| Decision                          | Rationale                                          |
|-----------------------------------|----------------------------------------------------|
| No HuggingFace datasets           | Per spec — pure PyTorch pipeline                   |
| No BERT / Word2Vec                | Phase 1 only — embeddings added in Phase 2         |
| Vocab from train only             | Prevents data leakage; dev/test tokens  `<UNK>`   |
| Labels from train only            | Consistent label space                             |
| Dynamic batch padding             | Memory-efficient vs. global max padding            |
| Label pad = -100                  | Standard PyTorch ignore_index for loss & CRF       |
| Unified `Disease` label           | NCBI subtypes merged to single entity type         |
| PEP 8, type hints, docstrings     | Production-quality code standard                   |
| Python `logging` module           | No print statements                                |

------------------------------------------------------------------------

End of Phase 1 LLD
