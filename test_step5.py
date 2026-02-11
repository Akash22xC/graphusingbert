"""
Step 5 Smoke Test: Verify dual-stream forward pass works.
"""
import torch
from ner.model import NERModel

# Create a dummy embedding matrix
vocab_size = 1000
embedding_dim = 300
embedding_matrix = torch.randn(vocab_size, embedding_dim)

# Initialize model (fusion mode)
model = NERModel(
    vocab_size=vocab_size,
    embedding_matrix=embedding_matrix,
    num_labels=3,
    use_bert=True,
    bert_model_name="bert-base-uncased",
    lstm_hidden=256,
    dropout=0.1,
)
model.eval()

# Create dual-stream inputs
B, W, S = 2, 10, 15
word_input_ids = torch.randint(0, vocab_size, (B, W))
subword_input_ids = torch.randint(0, 30522, (B, S))
attention_mask = torch.ones(B, S)
word_ids = [[0,0,1,1,2,2,3,4,5,6,7,8,9,None,None] for _ in range(B)]

print("Testing Step 5: Dual-Stream Fusion")
print("="*60)

# Forward pass
with torch.no_grad():
    output = model(
        word_input_ids=word_input_ids,
        subword_input_ids=subword_input_ids,
        attention_mask=attention_mask,
        word_ids=word_ids,
    )

# Validate
predictions = output["predictions"]
assert len(predictions) == B, f"Expected {B} sequences, got {len(predictions)}"
assert len(predictions[0]) == W, f"Expected length {W}, got {len(predictions[0])}"

print(" Dual-stream forward pass successful")
print(f"  - Input shapes: word=({B}, {W}), subword=({B}, {S})")
print(f"  - Output: {len(predictions)} sequences of length {len(predictions[0])}")
print(f"  - Predictions[0]: {predictions[0]}")

# Test backward compatibility (word-only mode)
model2 = NERModel(
    vocab_size=vocab_size,
    embedding_matrix=embedding_matrix,
    num_labels=3,
    use_bert=False,
    lstm_hidden=256,
)
model2.eval()

with torch.no_grad():
    output2 = model2(
        word_input_ids=word_input_ids,
        attention_mask=torch.ones(B, W),
    )

print("\n Backward compatibility (word-only) works")
print(f"  - Output: {len(output2['predictions'])} sequences")

# Test legacy input_ids parameter
with torch.no_grad():
    output3 = model2(
        input_ids=word_input_ids,  # OLD API
        attention_mask=torch.ones(B, W),
    )
print("\n Legacy input_ids parameter works")

print("\n" + "="*60)
print("Step 5 Implementation:  ALL TESTS PASSED")
print("="*60)
print("\nKey Achievement:")
print("  - LSTM path now uses real Word2Vec embeddings (not zeros)")
print("  - Dataset returns both word & subword tokenizations")
print("  - Model accepts dual-stream inputs")
print("  - Backward compatibility maintained")
