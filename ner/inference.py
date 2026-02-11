"""NER Inference: Prediction on raw text.

This module provides inference functions for making predictions on
new sentences using trained NER models.

Inference Flow
--------------
::

    Raw tokens: ["Huntington", "disease", "causes", "dementia"]
          |
          v
    Tokenization (word-level or BERT subword)
          |
          v
    Model forward pass (inference mode, labels=None)
          |
          v
    CRF Viterbi decoding
          |
          v
    Predicted labels: ["B-Disease", "I-Disease", "O", "O"]
          |
          v
    Entity extraction: [("Disease", "Huntington disease", (0, 2))]
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

# ------------------------------------------------------------------ #
# Logging                                                              #
# ------------------------------------------------------------------ #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ================================================================== #
# Entity Extraction from BIO Tags                                    #
# ================================================================== #

def extract_entities(
    tokens: List[str],
    labels: List[str],
) -> List[Tuple[str, str, Tuple[int, int]]]:
    """Extract entity spans from BIO-tagged sequence.
    
    Args:
        tokens: List of token strings.
        labels: List of BIO labels (e.g., ["B-Disease", "I-Disease", "O"]).
    
    Returns:
        List of tuples: ``(entity_type, entity_text, (start_idx, end_idx))``.
    
    Notes:
        - ``start_idx`` is inclusive, ``end_idx`` is exclusive.
        - Entity text is space-joined token sequence.
    
    Example:
        >>> tokens = ["Huntington", "disease", "is", "rare"]
        >>> labels = ["B-Disease", "I-Disease", "O", "O"]
        >>> entities = extract_entities(tokens, labels)
        >>> print(entities)
        [("Disease", "Huntington disease", (0, 2))]
    """
    entities = []
    current_entity = None
    current_tokens = []
    current_start = None
    
    for i, (token, label) in enumerate(zip(tokens, labels)):
        if label.startswith("B-"):
            # Save previous entity if exists
            if current_entity is not None:
                entity_text = " ".join(current_tokens)
                entities.append((current_entity, entity_text, (current_start, i)))
            
            # Start new entity
            current_entity = label[2:]  # Remove "B-" prefix
            current_tokens = [token]
            current_start = i
        
        elif label.startswith("I-"):
            # Continue current entity
            if current_entity is not None:
                current_tokens.append(token)
        
        else:  # "O" or other
            # End current entity
            if current_entity is not None:
                entity_text = " ".join(current_tokens)
                entities.append((current_entity, entity_text, (current_start, i)))
                current_entity = None
                current_tokens = []
                current_start = None
    
    # Handle last entity
    if current_entity is not None:
        entity_text = " ".join(current_tokens)
        entities.append((current_entity, entity_text, (current_start, len(tokens))))
    
    return entities


# ================================================================== #
# Inference Function                                                 #
# ================================================================== #

def predict_sentence(
    model: nn.Module,
    sentence: List[str],
    vocab: Any,
    id_to_label: Dict[int, str],
    tokenizer: Optional[Any] = None,
    device: torch.device = torch.device("cpu"),
) -> List[Tuple[str, str]]:
    """Predict NER labels for a single sentence.
    
    Args:
        model: NERModel instance.
        sentence: List of token strings (e.g., ["Huntington", "disease"]).
        vocab: Vocabulary instance (for word-level mode).
        id_to_label: Mapping from label ID to label string.
        tokenizer: BERT tokenizer (for BERT fusion mode, optional).
        device: torch.device (cpu or cuda).
    
    Returns:
        List of ``(token, predicted_label)`` tuples.
    
    Notes:
        - Automatically detects mode based on ``model.use_bert`` attribute.
        - **Word-level mode**: Uses ``vocab`` to convert tokens to IDs.
        - **BERT fusion mode**: Uses ``tokenizer`` for subword tokenization.
    
    Example (Word-level):
        >>> from ner.model import NERModel
        >>> from ner.dataset import Vocabulary
        >>> 
        >>> model = NERModel(use_bert=False, ...)
        >>> vocab = Vocabulary.build_from_sentences(train_sentences)
        >>> id_to_label = {0: "O", 1: "B-Disease", 2: "I-Disease"}
        >>> 
        >>> sentence = ["Huntington", "disease", "is", "rare"]
        >>> predictions = predict_sentence(model, sentence, vocab, id_to_label)
        >>> print(predictions)
        [("Huntington", ''B-Disease''), ("disease", ''I-Disease''), ...]
    
    Example (BERT fusion):
        >>> from transformers import AutoTokenizer
        >>> tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        >>> model = NERModel(use_bert=True, ...)
        >>> 
        >>> predictions = predict_sentence(
        ...     model, sentence, vocab, id_to_label, tokenizer=tokenizer
        ... )
    """
    model.eval()
    model.to(device)
    
    use_bert = getattr(model, "use_bert", False)
    
    # ============================================================ #
    # Word-Level Mode                                              #
    # ============================================================ #
    if not use_bert:
        # Convert tokens to IDs using vocabulary
        input_ids = [vocab.token_to_id.get(token, vocab.token_to_id["<UNK>"]) for token in sentence]
        input_ids_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)  # (1, W)
        attention_mask = torch.ones_like(input_ids_tensor).to(device)  # (1, W)
        
        with torch.no_grad():
            output = model(
                input_ids=input_ids_tensor,
                attention_mask=attention_mask,
                labels=None,  # Inference mode
            )
        
        predictions = output["predictions"][0]  # First (and only) sequence
        pred_labels = [id_to_label.get(pid, "O") for pid in predictions]
        
        return list(zip(sentence, pred_labels))
    
    # ============================================================ #
    # BERT Fusion Mode                                             #
    # ============================================================ #
    else:
        if tokenizer is None:
            raise ValueError("BERT fusion mode requires tokenizer argument")
        
        # Tokenize with BERT (preserve word boundaries)
        encoded = tokenizer(
            sentence,
            is_split_into_words=True,
            return_tensors="pt",
            padding=False,
            truncation=True,
        )
        
        subword_input_ids = encoded["input_ids"].to(device)  # (1, S)
        attention_mask = encoded["attention_mask"].to(device)  # (1, S)
        word_ids_list = encoded.word_ids(batch_index=0)  # List[Optional[int]]

        # Build word-level IDs for the LSTM path (Step 5 dual-stream fusion)
        word_input_ids = [
            vocab.token_to_id.get(token, vocab.token_to_id["<UNK>"])
            for token in sentence
        ]
        word_input_ids_tensor = torch.tensor([word_input_ids], dtype=torch.long).to(device)  # (1, W)
        
        with torch.no_grad():
            output = model(
                word_input_ids=word_input_ids_tensor,
                subword_input_ids=subword_input_ids,
                attention_mask=attention_mask,
                labels=None,  # Inference mode
                word_ids=[word_ids_list],  # Wrap in list for batch
            )
        
        # Step 5: fusion mode returns WORD-level predictions (length W)
        predictions = output["predictions"][0]
        pred_labels = [id_to_label.get(pid, "O") for pid in predictions]
        return list(zip(sentence, pred_labels))


# ================================================================== #
# Batch Inference                                                    #
# ================================================================== #

def predict_batch(
    model: nn.Module,
    sentences: List[List[str]],
    vocab: Any,
    id_to_label: Dict[int, str],
    tokenizer: Optional[Any] = None,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 32,
) -> List[List[Tuple[str, str]]]:
    """Predict NER labels for multiple sentences (batched inference).
    
    Args:
        model: NERModel instance.
        sentences: List of token sequences.
        vocab: Vocabulary instance.
        id_to_label: Label ID to label string mapping.
        tokenizer: BERT tokenizer (optional, for BERT mode).
        device: torch.device.
        batch_size: Batch size for inference.
    
    Returns:
        List of predictions, one per sentence.
        Each prediction is a list of ``(token, label)`` tuples.
    
    Example:
        >>> sentences = [
        ...     ["Huntington", "disease"],
        ...     ["Diabetes", "treatment"],
        ... ]
        >>> predictions = predict_batch(model, sentences, vocab, id_to_label)
        >>> for sent, preds in zip(sentences, predictions):
        ...     print(sent, preds)
    """
    all_predictions = []
    
    for i in range(0, len(sentences), batch_size):
        batch_sentences = sentences[i:i+batch_size]
        
        batch_preds = [
            predict_sentence(model, sent, vocab, id_to_label, tokenizer, device)
            for sent in batch_sentences
        ]
        
        all_predictions.extend(batch_preds)
    
    return all_predictions


# ================================================================== #
# Smoke Test                                                         #
# ================================================================== #

if __name__ == "__main__":
    logger.info("=== inference.py smoke test ===")
    
    # Test entity extraction
    tokens = ["Huntington", "disease", "is", "a", "rare", "genetic", "disorder"]
    labels = ["B-Disease", "I-Disease", "O", "O", "O", "O", "B-Disease"]
    
    entities = extract_entities(tokens, labels)
    logger.info(f"Extracted entities: {entities}")
    
    assert len(entities) == 2
    assert entities[0] == ("Disease", "Huntington disease", (0, 2))
    assert entities[1] == ("Disease", "disorder", (6, 7))
    
    logger.info(" Entity extraction works correctly")
    logger.info("\n=== inference.py smoke test passed ===")
