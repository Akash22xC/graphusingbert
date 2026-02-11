# Step 5 — Dual-Stream Fusion Completion

**Date:** February 10, 2026
**Status:**  COMPLETE - All Tests Passing

## Overview

Step 5 completes the dual-stream fusion architecture by fixing the limitation where the dataset only provided either word-level OR subword-level tokenizations, causing the LSTM path to use zero placeholders during fusion mode.

## Problem Statement

**Before Step 5:**
- Dataset's `_getitem_bert()` returned only subword tokenizations
- Model's `_forward_bert_fusion()` used `torch.zeros()` for LSTM embeddings
- Fusion mode didn't actually fuse — BERT path dominated with zeros for LSTM
- Comment in code: `# TODO(Step 5): Replace with real Word2Vec + LSTM processing`

**After Step 5:**
- Dataset returns BOTH word and subword tokenizations simultaneously
- Model uses real Word2Vec + BiLSTM for the LSTM path
- True dual-stream fusion: (Word2VecLSTM) + (BERTPool)  Attention Fusion
- Added runtime assertion to prevent regression: `assert lstm_output.abs().sum() > 0`

## Architecture Changes

### Data Pipeline (`ner/dataset.py`)

**Modified: `_getitem_bert()`**
- **Before:** Returned 5 keys (subword_input_ids, attention_mask, labels, word_ids, word_length)
- **After:** Returns 7 keys:
  ```python
  {
      "word_input_ids": (W,),           # NEW - for LSTM path
      "word_length": int,                # NEW - word sequence length
      "subword_input_ids": (S,),        # For BERT path
      "attention_mask": (S,),           # For BERT path
      "labels": (W,),                    # Aligned to word-level
      "word_ids": List[Optional[int]],  # Subwordword mapping
      "subword_length": int,             # Subword sequence length
  }
  ```

**Modified: `collate_fn()`**
- **Mode detection:** Checks for `"word_input_ids"` in batch to determine dual-stream
- **Dual-stream padding:** Pads word_input_ids to max W, subword_input_ids to max S
- **Output batch:**
  ```python
  {
      "word_input_ids": (B, W),         # Padded word-level
      "subword_input_ids": (B, S),      # Padded subword-level
      "attention_mask": (B, S),          # Subword mask
      "labels": (B, W),                  # Word-level labels
      "word_ids": List[List[int]]        # Mapping
  }
  ```

###  Model (`ner/model.py`)

**Modified: `forward()` signature**
```python
def forward(
    self,
    input_ids: torch.Tensor = None,                      # DEPRECATED (backward compat)
    word_input_ids: torch.Tensor = None,                 # NEW: (B, W)
    subword_input_ids: torch.Tensor = None,              # NEW: (B, S)
    attention_mask: torch.Tensor = None,
    labels: Optional[torch.Tensor] = None,
    word_ids: Optional[List[List[Optional[int]]]] = None,
) -> Dict[str, Any]:
```

**Key changes:**
1. Backward compatibility: `input_ids` parameter maintained for legacy code
2. Mode detection: `is_dual_stream = (self.use_bert and subword_input_ids is not None)`
3. Dispatch logic updated to pass both streams to fusion method

**Modified: `_forward_bert_fusion()` method**

**Signature change:**
```python
# Before
def _forward_bert_fusion(
    self,
    input_ids: torch.Tensor,              # (B, S) - subword only
    ...
)

# After
def _forward_bert_fusion(
    self,
    word_input_ids: torch.Tensor,          # (B, W) - NEW
    subword_input_ids: torch.Tensor,       # (B, S) - renamed
    ...
)
```

**Method body - Step 1: LSTM Path (FIXED)**
```python
# Before (Step 3)
lstm_output = torch.zeros(
    B, S, self.lstm_hidden * 2,
    device=input_ids.device,
)  # Placeholder!

# After (Step 5)
lstm_embed = self.embedding(word_input_ids)      # (B, W, 300)
lstm_output, _ = self.lstm(lstm_embed)            # (B, W, 512)

# Runtime assertion to prevent regression
assert lstm_output.abs().sum() > 0, \
    "LSTM output is all zeros! Check word_input_ids."
```

**Method body - Step 2: BERT Path**
```python
# Use subword_input_ids (not input_ids)
bert_output = self.bert(
    input_ids=subword_input_ids,  # (B, S)
    attention_mask=attention_mask,
).last_hidden_state                # (B, S, 768)

# Pool to word-level using W (not S)
bert_word_embeddings = pool_subwords_to_words(
    bert_output,
    word_ids,
    W,  # Word sequence length
)                                   # (B, W, 768)
```

**Method body - Step 3-6: Fusion  CRF (unchanged)**
- Fusion attention combines (B, W, 512) + (B, W, 768)
- Classifier  Emissions (B, W, C)
- CRF decode  Predictions

## Backward Compatibility

**Three calling conventions supported:**

1. **Word-only (legacy):**
   ```python
   model(input_ids=word_ids, attention_mask=mask)
   ```

2. **Word-only (explicit):**
   ```python
   model(word_input_ids=word_ids, attention_mask=mask)
   ```

3. **Dual-stream fusion:**
   ```python
   model(
       word_input_ids=word_ids,
       subword_input_ids=subword_ids,
       attention_mask=mask,
       word_ids=word_ids_mapping,
   )
   ```

## Testing

**Test Script:** `test_step5.py`

**Tests:**
1.  Dual-stream forward pass (fusion mode)
2.  Word-only mode (use_bert=False)
3.  Legacy `input_ids` parameter

**Results:**
```
Testing Step 5: Dual-Stream Fusion
============================================================
 Dual-stream forward pass successful
  - Input shapes: word=(2, 10), subword=(2, 15)
  - Output: 2 sequences of length 10
  - Predictions[0]: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

 Backward compatibility (word-only) works
  - Output: 2 sequences

 Legacy input_ids parameter works

============================================================
Step 5 Implementation:  ALL TESTS PASSED
============================================================
```

## Impact Summary

| Component | Before Step 5 | After Step 5 |
|-----------|---------------|--------------|
| **Dataset (BERT mode)** | Returns 5 keys (subword only) | Returns 7 keys (dual-stream) |
| **collate_fn** | Single stream padding | Dual-stream padding (W  S) |
| **Model forward** | 4 params | 6 params (backward compat) |
| **LSTM in fusion** | `torch.zeros()` placeholder | Real Word2Vec + BiLSTM |
| **Fusion quality** | BERT-only (no LSTM) | True dual-stream fusion |
| **Backward compat** | N/A |  Maintained |

## Code Statistics

**Modified Files:**
- `ner/dataset.py`: +60 lines (dual-stream tokenization)
- `ner/model.py`: +40 lines (dual-stream forward pass, assertion)

**Test Coverage:**
- 3 test scenarios
- 0 failures
- Runtime assertion prevents regression

## Next Steps

**Recommended:**
1. Run 1-epoch training to verify convergence with real dual-stream fusion
2. Compare metrics: word-only vs BERT-fusion vs dual-stream
3. Update LLD.MD with Step 5 section
4. Document fusion weight distributions during training

**Optional Enhancements:**
- Add logging to show fusion attention weights
- Create visualization of dual-stream flow
- Add gradient flow checks for both paths

## Related Documentation

- **Step 3 (Original Fusion):** `LLD.MD` section on BERT fusion
- **Step 4 (Training):** `lld-step4.md`
- **Architecture:** `step5-plan.md`
- **Implementation Guide:** `STEP5-IMPLEMENTATION-GUIDE.md`

---

**Author:** GitHub Copilot
**Model:** Claude Sonnet 4.5
**Completion Date:** February 10, 2026
