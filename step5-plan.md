# STEP 5: Dual-Stream Fusion Completion

## Objective
Fix the BERT fusion mode to simultaneously use both:
- Word-level input  Word2Vec  BiLSTM
- Subword-level input  BERT  Pool to words

## Current Limitation
The dataset returns either word OR subword tokens, but not both.
The model fusion path uses zeros for LSTM embeddings as a workaround.

## Solution Architecture

### Data Pipeline Changes
```
Input sentence: ["Huntington", "disease", "is", "rare"]


         Dual-Stream Tokenization                     

                                      
                                      
    Word Stream                   BERT Stream
                       
    word_vocab.encode()          bert_tokenizer()
                                      
                                      
    [234, 567, 12, 89]           [101, 145, 7632, 3033, 1012, ...]
    (B, W) = (1, 4)              (B, S) = (1, 8)
                                      
           
                       
              Batch Dictionary:
              {
                "word_input_ids": (B, W),
                "subword_input_ids": (B, S),
                "attention_mask": (B, S),
                "labels": (B, W),
                "word_ids": List[List[int]],
                "lengths": (B,)
              }
```

### Model Forward Changes
```python
def forward(
    word_input_ids: Tensor,      # (B, W) NEW
    subword_input_ids: Tensor,   # (B, S) renamed from input_ids
    attention_mask: Tensor,      # (B, S)
    labels: Optional[Tensor],    # (B, W)
    word_ids: Optional[List],    # List[List[int]]
) -> Dict[str, Any]:
```

### Fusion Path Data Flow
```
word_input_ids (B, W)              subword_input_ids (B, S)
                                           
                                           
  Embedding(V, 300)                   BERT(768)
                                           
                                           
  BiLSTM  (B, W, 512)              pool_subwords  (B, W, 768)
                                           
         Fusion 
                      
                      
                 (B, W, 512)
                      
                      
                 Classifier
                      
                      
                     CRF
```

## Implementation Plan

1. **Update NERDataset._getitem_bert()** 
   - Return both word_input_ids AND subword_input_ids
   - Keep labels at word-level (B, W)

2. **Update collate_fn()**
   - Pad word_input_ids to max_word_len
   - Pad subword_input_ids to max_subword_len
   - Return both in batch dict

3. **Update NERModel.forward()**
   - Accept word_input_ids parameter
   - Accept subword_input_ids (rename from input_ids)
   - Mode dispatch based on presence of both

4. **Update _forward_bert_fusion()**
   - Use word_input_ids for LSTM path
   - Use subword_input_ids for BERT path
   - Remove zero placeholder logic
   - Add assertion: lstm_output.abs().sum() > 0

5. **Backward Compatibility**
   - Word-level mode unchanged (only uses word_input_ids)
   - Fusion mode uses both streams

## Validation Tests

1. Forward pass smoke test with both streams
2. Shape logging for each path
3. Fusion weight distribution check
4. Training convergence test (1 epoch)

## Files Modified
- ner/dataset.py (~50 lines changed)
- ner/model.py (~30 lines changed)
- lld.md (add Step 5 section)
- lld-step5.md (new documentation)

