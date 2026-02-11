# Step 6 — LLD.MD vs Codebase Verification + Phase 3 Kickoff (Relation Extraction)

**Date:** February 11, 2026  
**Status:** PARTIAL — Phases 1–2 (NER) implemented; Phases 3–7 (RE/KG/QA) not implemented in this repo yet

## Goal Of This Step

1. Verify what parts of `LLD.MD` are already implemented in the current codebase.
2. Record gaps/deviations between `LLD.MD` and the current implementation.
3. Define the concrete deliverables for the next phase: **Relation Extraction (CrossRE-BERT)** and downstream KG construction.

## Verified Implementation Coverage (From `LLD.MD`)

| LLD Area | Expected In `LLD.MD` | Found In Codebase | Status |
|---|---|---|---|
| Phase 1: Corpus collection | NCBI Disease Corpus raw PubTator splits | `NCBItrainset_corpus.txt`, `NCBIdevelopset_corpus.txt`, `NCBItestset_corpus.txt` | Implemented |
| Phase 1: PubTator -> CoNLL | `preprocessing/ncbi_to_conll.py` conversion pipeline | `preprocessing/ncbi_to_conll.py` | Implemented |
| Phase 1: CoNLL artifacts | `data/train.tsv`, `data/dev.tsv`, `data/test.tsv` | `data/train.tsv`, `data/dev.tsv`, `data/test.tsv` | Implemented |
| Phase 1: Data loading | `ner/dataset.py` (dataset + collation) | `ner/dataset.py` | Implemented |
| Phase 2: BERT alignment | `ner/tokenizer_utils.py` alignment helpers | `ner/tokenizer_utils.py` | Implemented |
| Phase 2: Word2Vec embeddings | `ner/embeddings.py` + saved model | `ner/embeddings.py`, `data/word2vec.model` | Implemented |
| Phase 2: NER model | BiLSTM + FusionAtt + CRF | `ner/model.py`, `ner/fusion_attention.py`, `ner/crf_layer.py` | Implemented |
| Phase 2: Train/Eval/Infer | training loop + metrics + inference | `ner/train.py`, `ner/evaluate.py`, `ner/inference.py` | Implemented |
| Phase 2: Dual-stream fusion (post-Step 5) | (Not described in `LLD.MD` yet) | `ner/dataset.py`, `ner/model.py`, `test_step5.py`, `lld-step5.md` | Implemented |
| Phase 3: Relation extraction | CrossRE-BERT + entity-pair prep | (no `relation_extraction/` directory) | Not implemented |
| Phase 4: Triple construction | (Entity1, Relation, Entity2) JSON | Not found | Not implemented |
| Phase 5: Entity alignment | normalization + similarity merge | Not found | Not implemented |
| Phase 6: Graph DB (Neo4j) | node/edge schema + insertion | Not found | Not implemented |
| Phase 7: QA system | intent + Cypher + LLM formatting | Not found | Not implemented |

## Notes / Deviations From `LLD.MD`

1. **Dual-stream fusion exists in code but is not reflected in `LLD.MD`.**
   - Current fusion mode uses:
     - `word_input_ids` for Word2Vec + BiLSTM (word-level stream)
     - `subword_input_ids` + `attention_mask` for BERT (subword stream)
     - pooled BERT-to-word embeddings + dynamic fusion + CRF decode (word-level)
2. **`LLD.MD` project structure lists `relation_extraction/`, `graph/`, `qa/`, but these folders are not present** in this repo root.
3. **Label supervision in fusion mode is word-level in the implementation.**
   - The dataset returns `labels` aligned to words (shape `(W,)`) in BERT mode to match the CRF decode length `(W)`.

## What Is Complete (Repository Reality)

NER is complete through Step 5:

1. Step 1 (data pipeline): `lld-step1.md`
2. Step 2 (BERT alignment + Word2Vec): `lld-step2.md`
3. Step 3 (BiLSTM + FusionAtt + CRF): `lld-step3.md`
4. Step 4 (train/eval/infer/checkpointing): `lld-step4.md`
5. Step 5 (dual-stream fusion fixed): `lld-step5.md`

## Step 6 Deliverables (Next Implementation Scope)

This repo’s next missing blocks relative to `LLD.MD` start at **Phase 3**.

### A) Relation Extraction (CrossRE-BERT) — Minimal Viable Module

Recommended folder layout (to match `LLD.MD`):

1. `relation_extraction/dataset.py`
2. `relation_extraction/model.py`
3. `relation_extraction/train.py`
4. `relation_extraction/evaluate.py`

Core behaviors expected by `LLD.MD`:

1. Build entity pairs from NER outputs (gold or predicted).
2. Insert entity markers (`<E1> ... </E1>`, `<E2> ... </E2>`) and create inputs for BERT.
3. Train a classifier over relation labels (including `NoRelation`).
4. Output relation predictions as JSON records:
   ```json
   {"head":"aspirin","relation":"Treats","tail":"fever"}
   ```

### B) Triple Construction (Phase 4)

1. Convert RE outputs into a triple list.
2. Define a stable JSON schema for triples to support later graph insertion.

### C) Entity Alignment (Phase 5)

1. Normalize entity strings (lowercase, whitespace/punctuation normalization).
2. Deduplicate exact matches.
3. (Optional) add embedding-based merge thresholding.

### D) Graph Storage (Neo4j) + QA (Phases 6–7)

Not started in this repo; should be treated as downstream once RE + triples stabilize.

## Acceptance Criteria For Closing Step 6

Step 6 is considered complete when:

1. `relation_extraction/` exists with a runnable train/eval loop (even if baseline).
2. A small end-to-end demo exists: text -> NER -> candidate pairs -> RE -> triples (JSON).
3. `LLD.MD` is updated to reflect the Step 5 dual-stream design (documentation parity).

---

**Author:** Codex (documentation update)  
**Completion Date:** February 11, 2026
