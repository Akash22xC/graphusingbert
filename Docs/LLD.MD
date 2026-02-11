# Dynamic Knowledge Graph Construction + NER/RE System

## Low-Level Design (LLD)

------------------------------------------------------------------------

# System Overview

    Raw Text (NCBI PubTator)
       
    Preprocessing (PubTator  CoNLL TSV)
       
    NER (BERT + FusionAtt + CRF)
       
    Relation Extraction (CrossRE-BERT)
       
    Triple Construction
       
    Entity Alignment
       
    Graph Storage (Neo4j)
       
    QA System (KG + LLM)

------------------------------------------------------------------------

# PHASE 1 --- DATA PIPELINE

## 1. Corpus Collection

-   Source: NCBI Disease Corpus (793 PubMed abstracts, 6892 disease mentions)
-   Splits: Train (593 docs) | Dev (100 docs) | Test (100 docs)
-   Raw format: PubTator (PMID|t|title, PMID|a|abstract, offset annotations)
-   Clean encoding (UTF-8)

### 1a. PubTator-to-CoNLL Conversion (`preprocessing/ncbi_to_conll.py`)

Pipeline:
1. Parse PubTator documents (title + abstract + character-offset annotations)
2. Sentence segmentation (regex-based)
3. Whitespace + punctuation tokenisation with character-offset tracking
4. Map character-level annotations to token-level BIO tags
5. Write CoNLL TSV files

Output format (CoNLL TSV):

```
token<TAB>BIO-label
(blank line separates sentences)

Example:
Aspirin    B-Disease
treats     O
fever      B-Disease
```

### 1b. Data Loading (`ner/dataset.py`)

Components:
-   `load_conll(path) -> List[Tuple[List[str], List[str]]]`
-   `Vocabulary` class (tokenid, `<PAD>`=0, `<UNK>`=1)
-   `build_label_maps(sentences) -> (label_to_id, id_to_label)`
-   `NERDataset(Dataset)` -- supports **word-level** and **BERT fusion** (dual-stream) modes
-   `collate_fn(batch)` -- dynamic per-batch padding; supports dual-stream fusion and propagates `word_ids`
-   `make_collate_fn(pad_token_id)` -- factory for custom-padded collation
-   `build_dataloader()` -- convenience wrapper (accepts `use_bert`, `tokenizer`)

Data flow (word-level mode):

    CoNLL TSV
       
    load_conll()
       
    Vocabulary.build_from_sentences()   (train set only)
    build_label_maps()                  (train set only)
       
    NERDataset(use_bert=False)
       
    DataLoader + collate_fn
       
    Batched tensors: {input_ids, labels, attention_mask, lengths}

Data flow (BERT fusion / dual-stream mode):

    CoNLL TSV
       
    load_conll()
       
    Vocabulary.build_from_sentences()   (train set only)
    build_label_maps()                  (train set only)
       
    NERDataset(use_bert=True, tokenizer=...)
       
    DataLoader + collate_fn
       
    Batched tensors: {word_input_ids, subword_input_ids, attention_mask, labels, word_ids, word_lengths, subword_lengths}

Tensor shapes per batch:
-   Word-level mode:
    -   `input_ids`      : `(B, W)` LongTensor
    -   `labels`         : `(B, W)` LongTensor  (pad = -100)
    -   `attention_mask`  : `(B, W)` LongTensor
    -   `lengths`        : `(B,)` LongTensor
-   Dual-stream fusion mode:
    -   `word_input_ids`      : `(B, W)` LongTensor
    -   `subword_input_ids`   : `(B, S)` LongTensor
    -   `labels`              : `(B, W)` LongTensor  (pad = -100; supervision at word level)
    -   `attention_mask`      : `(B, S)` LongTensor
    -   `word_lengths`        : `(B,)` LongTensor
    -   `subword_lengths`     : `(B,)` LongTensor
    -   `word_ids`            : `List[List[Optional[int]]]` (NOT a tensor)

------------------------------------------------------------------------

## 2. Schema Definition

### Entity Types (Phase 1 — NCBI Disease Corpus)

-   Disease (unified from: SpecificDisease, DiseaseClass, CompositeMention, Modifier)

### Entity Types (Future Phases)

-   Disease
-   Chemical
-   Symptom
-   Treatment
-   Anatomy

### BIO Label Set (Phase 1)

-   O       (outside, id=0)
-   B-Disease (begin entity, id=1)
-   I-Disease (inside entity, id=2)

### Relation Types (Future Phases)

-   Causes
-   Treated_By
-   Located_In
-   Associated_With

------------------------------------------------------------------------

## 3. Embedding Preparation (Step 2)

### 3a. BERT Tokenizer Alignment (`ner/tokenizer_utils.py`)

Model: `bert-base-uncased` (vocab_size=30,522)

Purpose: Convert word-level BIO labels to subword-level labels that
align with BERT's WordPiece tokenisation.

Functions:
-   `load_bert_tokenizer(name) -> PreTrainedTokenizerFast`
-   `align_labels_with_bert(tokens, labels, tokenizer, label_to_id, max_length)`
-   `align_batch(batch_tokens, batch_labels, tokenizer, label_to_id, max_length)`

Label alignment rules:
-   `[CLS]`, `[SEP]` tokens  label = **-100** (ignored in loss)
-   First subword of a word  **original BIO label**
-   Continuation subwords  **I-XXX** form (B-Disease  I-Disease)
-   Padding positions  label = **-100**

Example:

```
Word tokens:  ["Huntington", "disease", "is", ...]
BIO labels:   ["B-Disease",  "I-Disease","O", ...]

Subword tokens: [CLS] hunt ##ington disease is ...  [SEP]
Aligned labels: -100  B-Dis  I-Dis   I-Dis  O  ... -100
```

Return dict per sentence:
-   `input_ids`      : `LongTensor (S,)`
-   `attention_mask`  : `LongTensor (S,)`
-   `labels`         : `LongTensor (S,)` (-100 for special tokens)
-   `word_ids`       : `List[Optional[int]]` length S

Note:
- In the Step 5 dual-stream NER fusion implementation, `input_ids`/`attention_mask`/`word_ids` are used to drive the BERT path and pooling.
- Training supervision (`labels`) is applied at the word level (shape `(W,)`) to match CRF decoding length `(W)`.

### 3b. Word2Vec Embeddings (`ner/embeddings.py`)

Training algorithm: Skip-gram (`sg=1`)
Dimensionality: 300
Trained on: CoNLL training sentences (word-level tokens)

Functions:
-   `train_word2vec(sentences, save_path, vector_size, ...) -> Word2Vec`
-   `load_word2vec(path) -> Word2Vec`
-   `build_embedding_matrix(vocab, w2v_model, vector_size) -> FloatTensor`

Embedding matrix construction:
-   Shape: `(V, D)` where V = vocab size, D = vector_size (300)
-   `<PAD>` row (id=0): **all zeros** (no gradient signal)
-   `<UNK>` row (id=1): **random normal** (std=0.05)
-   Known tokens: pretrained Word2Vec vectors
-   Unknown tokens: random normal (std=0.05)

Usage with PyTorch:

```python
matrix = build_embedding_matrix(vocab, w2v_model)
embedding = nn.Embedding.from_pretrained(matrix, freeze=False, padding_idx=0)
```

Statistics (NCBI corpus):
-   Vocabulary size: 10,228
-   Trained word types: 10,226
-   Coverage: ~100%  (only PAD and UNK are not in Word2Vec)

### 3c. Dual-Mode NERDataset

The `NERDataset` class supports two modes via the `use_bert` flag:

| Feature           | Word-level (`use_bert=False`) | BERT subword (`use_bert=True`)  |
|-------------------|-------------------------------|---------------------------------|
| Tokenization      | Project `Vocabulary`          | BERT WordPiece                  |
| Sequence length   | Word count (W)                | Subword count incl. [CLS]/[SEP] (S) |
| `input_ids` range | `[0, vocab_size)`             | `[0, 30522)` (BERT vocab)      |
| `word_ids` key    | Not present                   | `List[Optional[int]]`           |
| Label padding     | -100                          | -100                            |

------------------------------------------------------------------------

# PHASE 2 --- NAMED ENTITY RECOGNITION

Architecture: BERT + Word2Vec + BiLSTM + Dynamic Attention + CRF

**Implementation Status:**  Step 3 Complete

------------------------------------------------------------------------

## Model Architecture Overview

```
Input Tokens
     |
     
                               
                               
Word2Vec (V, 300)          BERT (30522, 768)
                               
                               
BiLSTM (W, 512)           Subword (S, 768)
                               
                               
                          Pool  Word (W, 768)
                               
      Fusion 
              
              
        Linear (W, C)
              
              
         CRF Decode
              
              
        Predictions
```

------------------------------------------------------------------------

## 4a. BiLSTM Layer (`ner/model.py`)

Module: `nn.LSTM(input_size=300, hidden_size=256, num_layers=1, bidirectional=True)`

Input:
-   Word2Vec embeddings: `(B, W, 300)`

Output:
-   BiLSTM hidden states: `(B, W, 512)`  (256  2 from bidirectional)

Purpose:
-   Capture sequential dependencies and long-range context
-   Bidirectional processing for both forward and backward context

------------------------------------------------------------------------

## 4b. Subword-to-Word Pooling

Function: `pool_subwords_to_words(subword_embeddings, word_ids_batch, max_word_len)`

Input:
-   BERT last hidden state: `(B, S, 768)`
-   word_ids mapping: `List[List[Optional[int]]]` length B

Strategy:
-   **Mean pooling** over all subword tokens belonging to the same word index
-   Example: `["hunt", "##ington"]`  average their embeddings

Output:
-   Word-level BERT embeddings: `(B, W, 768)`

------------------------------------------------------------------------

## 4c. Dynamic Attention Fusion (`ner/fusion_attention.py`)

Module: `DynamicAttentionFusion(lstm_dim=512, bert_dim=768, common_dim=512)`

Mathematical Formulation:
1. Project BERT to common dimension:
   ```
   B_proj = Linear_768512(B)                    # (B, W, 512)
   ```

2. Compute sequence-level aggregations:
   ```
   L_mean = Σ(L * mask) / Σ(mask)                # (B, 512)
   B_mean = Σ(B_proj * mask) / Σ(mask)           # (B, 512)
   ```

3. Compute attention weight:
   ```
   score = W1L_mean + W2B_mean + b             # (B, 1)
   α = sigmoid(score)                            # (B, 1)
   ```

4. Fuse per token:
   ```
   F_i = α  L_i + (1-α)  B_proj_i              # (B, W, 512)
   ```

Input:
-   LSTM output: `(B, W, 512)`
-   BERT word embeddings: `(B, W, 768)`
-   Attention mask: `(B, W)`

Output:
-   Fused embeddings: `(B, W, 512)`

Key feature:
-   Global attention weight `α` shared across all tokens in a sequence
-   Dynamically balances BERT vs LSTM contributions

------------------------------------------------------------------------

## 4d. CRF Layer (`ner/crf_layer.py`)

Module: `CRFLayer(num_labels=3)` — wrapper around TorchCRF

Transition matrix:
-   Learnable `(C, C)` matrix encoding BIO tag transition probabilities
-   Prevents invalid sequences (e.g., `I-Disease` following `O`)

Forward pass (training):
```python
loss = crf(emissions, labels, mask)              # NLL loss (scalar)
```

Decoding (inference):
```python
predictions = crf.decode(emissions, mask)        # List[List[int]]
```

Algorithm:
-   **Viterbi decoding** — globally optimal sequence

Mathematical Background:
```
P(y|E) = exp(Score(y, E)) / Z(E)

where:
  Score(y, E) = Σ_i E[i, y_i] + Σ_i T[y_i, y_{i+1}]
  T = learned transition matrix
  Z(E) = partition function
```

------------------------------------------------------------------------

## 4e. NERModel Class

Constructor:
```python
NERModel(
    vocab_size: int,
    embedding_matrix: torch.Tensor,      # (V, 300)
    num_labels: int,
    lstm_hidden: int = 256,
    lstm_layers: int = 1,
    dropout: float = 0.1,
    use_bert: bool = False,
    bert_model_name: str = "bert-base-uncased",
)
```

Components:
-   `self.embedding` — Word2Vec embedding layer `(V, 300)`
-   `self.lstm` — BiLSTM `(300  512)`
-   `self.bert` — BERT model (optional, if `use_bert=True`)
-   `self.fusion` — Dynamic attention fusion (optional)
-   `self.classifier` — Linear layer `(512  C)`
-   `self.crf` — CRF layer

Forward signature:
```python
def forward(
    input_ids: torch.Tensor = None,                      # DEPRECATED (word-level backward compat)
    word_input_ids: torch.Tensor = None,                 # (B, W) word vocab IDs
    subword_input_ids: torch.Tensor = None,              # (B, S) BERT subword IDs
    attention_mask: torch.Tensor = None,
    labels: Optional[torch.Tensor] = None,
    word_ids: Optional[List[List[Optional[int]]]] = None,
) -> Dict[str, Any]
```

Return dict:
-   `loss` (Tensor, scalar): NLL loss if labels provided
-   `predictions` (List[List[int]]): Decoded BIO tag sequences

Modes:
1. **Word-level only** (`use_bert=False`):
   ```
   Word2Vec  BiLSTM  Linear  CRF
   ```

2. **BERT fusion (dual-stream)** (`use_bert=True`):
   ```
   (Word2VecBiLSTM) + (BERTPool)  Fusion  Linear  CRF
   ```

Model size (NCBI corpus):
-   Word-level only: ~1.3M parameters
-   With BERT: ~111M parameters (BERT contributes ~110M)

------------------------------------------------------------------------

## 4f. Tensor Flow Summary

**Word-level mode:**
```
input_ids:     (B, W)
  
embedding:     (B, W, 300)
  
lstm:          (B, W, 512)
  
dropout:       (B, W, 512)
  
classifier:    (B, W, C)
  
crf.decode:    List[List[int]] — B sequences
```

**BERT fusion mode:**
```
word_input_ids:       (B, W)    [word vocab for LSTM]
subword_input_ids:    (B, S)    [BERT subword]

bert:                 (B, S, 768)
pool_subwords:        (B, W, 768)

lstm:                 (B, W, 512)
fusion:               (B, W, 512)
classifier:           (B, W, C)
crf.decode:           List[List[int]]
```

------------------------------------------------------------------------

## 4g. Step 5 (NER): Dual-Stream Fusion Completion

Problem (historical):
- BERT fusion required both word-level and subword-level inputs, but the dataset originally provided only one stream at a time.
- Fusion mode therefore used a placeholder zero tensor for the LSTM path, so the model was effectively BERT-only during fusion.

Implemented resolution (current codebase):
- `ner/dataset.py` BERT mode returns dual-stream inputs:
  - `word_input_ids` (word vocab IDs) for Word2Vec + BiLSTM
  - `subword_input_ids` + `attention_mask` + `word_ids` for BERT + pooling-to-words
- `ner/model.py` consumes both streams in fusion mode, runs a real BiLSTM path, pools BERT subwords to word embeddings, fuses, then applies CRF at word length `W`.
- Supervision uses word-level `labels` (shape `(W,)`) to match CRF decoding length.
- Backward compatibility is preserved via the deprecated `input_ids` parameter for word-level mode.

Validation:
- `test_step5.py` contains forward-pass smoke tests for dual-stream fusion and backward-compat calls.

------------------------------------------------------------------------

## 4h. Training Output

Entity predictions format:

``` json
{
  "entities": [
    {"text": "diabetes", "type": "Disease"}
  ]
}
```

------------------------------------------------------------------------

# PHASE 3 --- RELATION EXTRACTION

Model: CrossRE-BERT

## RE Step 1: Prepare Entity Pairs

Insert entity markers:

    [CLS] <E1> aspirin </E1> treats <E2> fever </E2>

## RE Step 2: BERT Encoding

## RE Step 3: Cross-Entity Attention

Multi-head attention between entity embeddings

## RE Step 4: Feature Fusion

Concatenate: - e1 - e2 - e1  e2 - e1  e2 - Position embeddings -
Cross-attention output

## RE Step 5: Classification

Softmax over relation classes

Output:

``` json
{
  "head": "aspirin",
  "relation": "Treats",
  "tail": "fever"
}
```

------------------------------------------------------------------------

# PHASE 4 --- TRIPLE CONSTRUCTION

Format: (Entity1, Relation, Entity2)

Store as structured JSON for graph insertion.

------------------------------------------------------------------------

# PHASE 5 --- ENTITY ALIGNMENT

-   Lowercase normalization
-   Remove duplicates
-   Embedding similarity threshold merge (\>0.85)

------------------------------------------------------------------------

# PHASE 6 --- GRAPH DATABASE (Neo4j)

## Node Schema

    (:Entity {
        id: string,
        name: string,
        type: string
    })

## Relationship Schema

    (:Entity)-[:RELATION_TYPE]->(:Entity)

Create index on: - name - type

------------------------------------------------------------------------

# PHASE 7 --- QA SYSTEM

Pipeline:

    User Question
       
    NER
       
    Intent Classification
       
    Cypher Query Generation
       
    Neo4j Retrieval
       
    LLM Response Formatting

Example Cypher:

``` cypher
MATCH (a:Entity {name:"aspirin"})-[:Treats]->(b)
RETURN b.name
```

------------------------------------------------------------------------

# Training Parameters

NER: - Optimizer: Adam - Learning Rate: 5e-5 - Epochs: 30 - Batch Size:
24

Relation Extraction: - Learning Rate: 3e-5 - Epochs: 10 - Batch Size: 32

------------------------------------------------------------------------

# Project Structure

    project/
     data/
        train.tsv                # CoNLL-formatted (token<TAB>BIO-label)
        dev.tsv
        test.tsv
        word2vec.model           # Trained gensim Word2Vec model
     preprocessing/
        __init__.py
        ncbi_to_conll.py         # PubTator -> CoNLL converter
     ner/
        __init__.py
        dataset.py               # Data pipeline (word-only + dual-stream fusion)
        tokenizer_utils.py       # BERT subword alignment helpers
        embeddings.py            # Word2Vec training + embedding matrix
        fusion_attention.py      # Dynamic attention fusion
        crf_layer.py             # CRF layer wrapper
        model.py                 # NER model (word-only + BERT fusion)
        train.py                 # Training loop + checkpointing
        evaluate.py              # Token/entity F1 evaluation
        inference.py             # Inference + entity extraction
     test_step5.py               # Dual-stream fusion smoke tests
     relation_extraction/        # (planned; not present in repo yet)
     graph/                      # (planned; not present in repo yet)
     qa/                         # (planned; not present in repo yet)
     requirements.txt            # torch, transformers, gensim, TorchCRF
     LLD.MD
     lld-step1.md
     lld-step2.md
     lld-step3.md
     lld-step4.md
     lld-step5.md
     lld-step6.md

------------------------------------------------------------------------

End of Low-Level Design Document
