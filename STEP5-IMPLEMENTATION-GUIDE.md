# Step 5 Implementation Guide

## Status: DESIGN PHASE

This document outlines the required changes to complete dual-stream fusion.

## Implementation Checklist

### Phase 1: Dataset Modification
- [ ] Update _getitem_bert() to return word_input_ids
- [ ] Update _getitem_bert() to return subword_input_ids  
- [ ] Keep labels at word-level (W, not S)
- [ ] Update collate_fn() to handle both streams
- [ ] Add unit tests for dual-stream batches

### Phase 2: Model Modification
- [ ] Update forward() signature with word_input_ids + subword_input_ids
- [ ] Add backward compatibility for input_ids parameter
- [ ] Update _forward_bert_fusion() to use word_input_ids for LSTM
- [ ] Remove zero placeholder logic
- [ ] Add assertion for non-zero LSTM output

### Phase 3: Validation
- [ ] Forward pass smoke test with dummy data
- [ ] Shape logging for LSTM path: (B, W, 512)
- [ ] Shape logging for BERT path: (B, S, 768)  (B, W, 768)
- [ ] Fusion weight distribution check (not 0 or 1)
- [ ] Training convergence test (1 epoch on small data)

### Phase 4: Documentation
- [ ] Update lld.md with Step 5 section
- [ ] Create lld-step5.md
- [ ] Update project structure in LLD
- [ ] Add dual-stream flow diagram

## Code Changes Required

See step5-plan.md for detailed implementation.

## Testing Strategy

\\\python
# Test 1: Dual-stream batch creation
from ner.dataset import NERDataset, build_dataloader

dataset = NERDataset(
    sentences=train_sentences,
    vocab=vocab,
    label_to_id=label_to_id,
    use_bert=True,
    tokenizer=tokenizer,
)

batch = next(iter(dataloader))
assert "word_input_ids" in batch
assert "subword_input_ids" in batch
assert batch["word_input_ids"].shape[1] != batch["subword_input_ids"].shape[1]
print(" Dual-stream batch created")

# Test 2: Model forward pass
output = model(
    word_input_ids=batch["word_input_ids"],
    subword_input_ids=batch["subword_input_ids"],
    attention_mask=batch["attention_mask"],
    labels=batch["labels"],
    word_ids=batch["word_ids"],
)
assert "loss" in output
assert "predictions" in output
print(" Dual-stream forward pass successful")

# Test 3: LSTM embeddings are real
# This should be checked inside _forward_bert_fusion with assertion
\\\

## Timeline Estimate
- Phase 1: 2 hours
- Phase 2: 2 hours
- Phase 3: 1 hour
- Phase 4: 1 hour
- **Total**: ~6 hours

