"""NER Evaluation: Token-level and entity-level metrics.

This module computes comprehensive evaluation metrics for NER models
including token-level precision/recall/F1 and entity-level span-based F1.

Metrics
-------
1. **Token-level**: Precision, Recall, F1 (ignoring label=-100)
2. **Entity-level**: BIO span-based F1 using seqeval library

Entity Extraction
-----------------
::

    Token sequence: ["Huntington", "disease", "is", "rare"]
    Predicted tags: [B-Disease,   I-Disease,  O,    O    ]
    
    Extracted entity: ("Disease", "Huntington disease", span=(0, 2))
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
    from seqeval.scheme import IOB2
    SEQEVAL_AVAILABLE = True
except ImportError:
    SEQEVAL_AVAILABLE = False
    logging.warning("seqeval not installed; entity-level metrics unavailable")

# ------------------------------------------------------------------ #
# Logging                                                              #
# ------------------------------------------------------------------ #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ================================================================== #
# Token-Level Metrics                                                #
# ================================================================== #

def compute_token_metrics(
    all_preds: List[int],
    all_labels: List[int],
) -> Dict[str, float]:
    """Compute token-level precision, recall, F1.
    
    Args:
        all_preds: Flattened list of predicted label IDs.
        all_labels: Flattened list of true label IDs.
    
    Returns:
        Dictionary with keys: ``precision``, ``recall``, ``f1``.
    
    Notes:
        - Ignores positions where ``label == -100`` (padding/special tokens).
        - Micro-averaged across all non-ignored tokens.
    
    Example:
        >>> preds = [0, 1, 2, 2, 0]
        >>> labels = [0, 1, 2, 0, 0]
        >>> metrics = compute_token_metrics(preds, labels)
        >>> print(metrics["f1"])
    """
    # Filter out ignored labels (-100)
    filtered_preds = []
    filtered_labels = []
    
    for pred, label in zip(all_preds, all_labels):
        if label != -100:
            filtered_preds.append(pred)
            filtered_labels.append(label)
    
    if len(filtered_labels) == 0:
        logger.warning("No valid labels found (all are -100)")
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    
    # Count true positives, false positives, false negatives
    tp = sum(1 for p, l in zip(filtered_preds, filtered_labels) if p == l and l != 0)
    fp = sum(1 for p, l in zip(filtered_preds, filtered_labels) if p != l and p != 0)
    fn = sum(1 for p, l in zip(filtered_preds, filtered_labels) if p != l and l != 0)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ================================================================== #
# Entity-Level Metrics (BIO Span-Based)                              #
# ================================================================== #

def compute_entity_metrics(
    all_pred_labels: List[List[str]],
    all_true_labels: List[List[str]],
) -> Dict[str, float]:
    """Compute entity-level F1 using seqeval (BIO span matching).
    
    Args:
        all_pred_labels: List of predicted label sequences (e.g., ["B-Disease", "I-Disease", "O"]).
        all_true_labels: List of true label sequences.
    
    Returns:
        Dictionary with keys: ``precision``, ``recall``, ``f1``, ``report``.
    
    Notes:
        - Uses ``seqeval`` library for BIO-aware span extraction.
        - Entities must match **exactly** (same span, same type).
        - Requires ``seqeval>=1.2.2``.
    
    Example:
        >>> pred = [["B-Disease", "I-Disease", "O"], ["O", "B-Disease", "O"]]
        >>> true = [["B-Disease", "I-Disease", "O"], ["B-Disease", "I-Disease", "O"]]
        >>> metrics = compute_entity_metrics(pred, true)
        >>> print(metrics["f1"])
    """
    if not SEQEVAL_AVAILABLE:
        logger.warning("seqeval not installed; returning zero metrics")
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "report": ""}
    
    precision = precision_score(all_true_labels, all_pred_labels, mode="strict", scheme=IOB2)
    recall = recall_score(all_true_labels, all_pred_labels, mode="strict", scheme=IOB2)
    f1 = f1_score(all_true_labels, all_pred_labels, mode="strict", scheme=IOB2)
    report = classification_report(all_true_labels, all_pred_labels, mode="strict", scheme=IOB2)
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "report": report,
    }


# ================================================================== #
# Evaluation Loop                                                    #
# ================================================================== #

def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    id_to_label: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Evaluate NER model on a dataset.
    
    Args:
        model: NERModel instance.
        dataloader: DataLoader for evaluation data.
        device: torch.device (cpu or cuda).
        id_to_label: Mapping from label ID to label string (for entity-level metrics).
    
    Returns:
        Dictionary with evaluation metrics:
        
        .. code-block:: python
        
            {
                "precision": float,        # Token-level
                "recall": float,           # Token-level
                "f1": float,               # Token-level
                "entity_precision": float, # Entity-level (if id_to_label provided)
                "entity_recall": float,
                "entity_f1": float,
                "entity_report": str,      # seqeval classification report
            }
    
    Evaluation Process
    ------------------
    1. Set model to eval mode: ``model.eval()``
    2. Disable gradients: ``torch.no_grad()``
    3. For each batch:
       - Forward pass: ``output = model(input_ids, attention_mask)``
       - Collect predictions: ``output["predictions"]``
       - Collect true labels
    4. Compute token-level metrics (P/R/F1)
    5. Compute entity-level metrics (BIO span-based F1 via seqeval)
    
    Example:
        >>> from ner.model import NERModel
        >>> from ner.dataset import build_dataloader
        >>> 
        >>> model = NERModel(...)
        >>> dev_loader = build_dataloader("data/dev.tsv", ...)
        >>> 
        >>> metrics = evaluate_model(
        ...     model=model,
        ...     dataloader=dev_loader,
        ...     device=torch.device("cuda"),
        ...     id_to_label={0: "O", 1: "B-Disease", 2: "I-Disease"},
        ... )
        >>> print(f"F1: {metrics["f1"]:.4f}")
    """
    model.eval()
    model.to(device)
    
    all_predictions = []  # List of label ID sequences (ragged)
    all_labels = []       # List of label ID sequences (ragged)
    all_pred_flat = []    # Flattened predictions
    all_label_flat = []   # Flattened labels
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            is_dual_stream = "subword_input_ids" in batch

            labels = batch["labels"]  # keep on CPU (list ops below)

            if not is_dual_stream:
                # Word-level mode
                word_input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)

                output = model(
                    word_input_ids=word_input_ids,
                    attention_mask=attention_mask,
                    labels=None,
                )
            else:
                # Dual-stream fusion mode (Step 5)
                word_input_ids = batch["word_input_ids"].to(device)
                subword_input_ids = batch["subword_input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)  # subword mask
                word_ids = batch.get("word_ids", None)  # list-of-lists

                output = model(
                    word_input_ids=word_input_ids,
                    subword_input_ids=subword_input_ids,
                    attention_mask=attention_mask,
                    labels=None,
                    word_ids=word_ids,
                )
            
            predictions = output["predictions"]  # List[List[int]], length B
            
            # Collect predictions and labels
            for i, pred_seq in enumerate(predictions):
                label_seq = labels[i].tolist()  # Convert tensor to list
                
                # Truncate to valid length (ignore padding)
                valid_length = (labels[i] != -100).sum().item()
                pred_seq_valid = pred_seq[:valid_length]
                label_seq_valid = label_seq[:valid_length]
                
                all_predictions.append(pred_seq_valid)
                all_labels.append(label_seq_valid)
                all_pred_flat.extend(pred_seq_valid)
                all_label_flat.extend(label_seq_valid)
    
    # ============================================================ #
    # Token-Level Metrics                                          #
    # ============================================================ #
    token_metrics = compute_token_metrics(all_pred_flat, all_label_flat)
    
    result = {
        "precision": token_metrics["precision"],
        "recall": token_metrics["recall"],
        "f1": token_metrics["f1"],
    }
    
    logger.info(
        f"Token-level P: {result['precision']:.4f} | "
        f"R: {result['recall']:.4f} | "
        f"F1: {result['f1']:.4f}"
    )
    
    # ============================================================ #
    # Entity-Level Metrics (if label mapping provided)             #
    # ============================================================ #
    if id_to_label is not None and SEQEVAL_AVAILABLE:
        # Convert ID sequences to label strings
        all_pred_labels = []
        all_true_labels = []
        
        for pred_seq, label_seq in zip(all_predictions, all_labels):
            pred_labels = [id_to_label.get(pid, "O") for pid in pred_seq]
            true_labels = [id_to_label.get(lid, "O") for lid in label_seq if lid != -100]
            
            # Ensure same length
            min_len = min(len(pred_labels), len(true_labels))
            all_pred_labels.append(pred_labels[:min_len])
            all_true_labels.append(true_labels[:min_len])
        
        entity_metrics = compute_entity_metrics(all_pred_labels, all_true_labels)
        
        result["entity_precision"] = entity_metrics["precision"]
        result["entity_recall"] = entity_metrics["recall"]
        result["entity_f1"] = entity_metrics["f1"]
        result["entity_report"] = entity_metrics["report"]
        
        logger.info(
            f"Entity-level P: {result['entity_precision']:.4f} | "
            f"R: {result['entity_recall']:.4f} | "
            f"F1: {result['entity_f1']:.4f}"
        )
        logger.info(f"\n{entity_metrics['report']}")
    
    return result


# ================================================================== #
# Smoke Test                                                         #
# ================================================================== #

if __name__ == "__main__":
    logger.info("=== evaluate.py smoke test ===")
    
    # Test token-level metrics
    preds = [0, 1, 2, 2, 0, 1, 0]
    labels = [0, 1, 2, 0, 0, 1, -100]  # -100 should be ignored
    
    metrics = compute_token_metrics(preds, labels)
    logger.info(
        f"Token metrics: P={metrics['precision']:.4f}, "
        f"R={metrics['recall']:.4f}, "
        f"F1={metrics['f1']:.4f}"
    )
    
    # Test entity-level metrics (if seqeval available)
    if SEQEVAL_AVAILABLE:
        pred_labels = [["B-Disease", "I-Disease", "O"], ["O", "B-Disease", "O"]]
        true_labels = [["B-Disease", "I-Disease", "O"], ["B-Disease", "I-Disease", "O"]]
        
        entity_metrics = compute_entity_metrics(pred_labels, true_labels)
        logger.info(
            f"Entity metrics: P={entity_metrics['precision']:.4f}, "
            f"R={entity_metrics['recall']:.4f}, "
            f"F1={entity_metrics['f1']:.4f}"
        )
    
    logger.info("\n=== evaluate.py smoke test passed ===")

