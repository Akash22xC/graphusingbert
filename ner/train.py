"""NER Training Loop: Training, validation, and checkpointing.

This module implements the complete training pipeline for the NER model
including learning rate scheduling, early stopping, and model checkpointing
based on validation F1 score.

Training Flow
-------------
::

    for epoch in epochs:
        model.train()
        for batch in train_loader:
            1. Forward pass  loss
            2. Backward pass
            3. Gradient clipping (max_norm=1.0)
            4. Optimizer step
            5. Scheduler step (optional)
        
        model.eval()
        dev_metrics = evaluate_model(dev_loader)
        
        if dev_metrics["f1"] > best_f1:
            save_checkpoint()
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            break  # Early stopping
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader

# ------------------------------------------------------------------ #
# Logging                                                              #
# ------------------------------------------------------------------ #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ================================================================== #
# Reproducibility                                                    #
# ================================================================== #

def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across torch, numpy, random.
    
    Args:
        seed: Random seed value.
    
    Notes:
        - Sets ``torch.manual_seed()``, ``torch.cuda.manual_seed_all()``
        - Sets ``np.random.seed()``, ``random.seed()``
        - Enables ``torch.backends.cudnn.deterministic`` (may reduce perf)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Enable deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Random seed set to {seed} (deterministic mode enabled)")


# ================================================================== #
# Training Loop                                                      #
# ================================================================== #

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    dev_loader: DataLoader,
    optimizer: Optimizer,
    num_epochs: int,
    device: torch.device,
    scheduler: Optional[_LRScheduler] = None,
    max_grad_norm: float = 1.0,
    checkpoint_dir: str = "ner/checkpoints",
    patience: int = 3,
    label_to_id: Optional[Dict[str, int]] = None,
    id_to_label: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Train NER model with validation monitoring and early stopping.
    
    Args:
        model: NERModel instance.
        train_loader: DataLoader for training data.
        dev_loader: DataLoader for validation data.
        optimizer: PyTorch optimizer (e.g., Adam).
        num_epochs: Maximum number of training epochs.
        device: torch.device (cpu or cuda).
        scheduler: Optional learning rate scheduler.
        max_grad_norm: Maximum gradient norm for clipping (default 1.0).
        checkpoint_dir: Directory to save model checkpoints.
        patience: Early stopping patience (default 3 epochs).
        label_to_id: Label-to-ID mapping (saved in checkpoint).
        id_to_label: ID-to-label mapping (saved in checkpoint).
    
    Returns:
        Dictionary with training history:
        
        .. code-block:: python
        
            {
                "best_epoch": int,
                "best_f1": float,
                "train_losses": List[float],
                "dev_f1_scores": List[float],
            }
    
    Training Loop
    -------------
    1. Forward pass: ``output = model(input_ids, attention_mask, labels)``
    2. Loss: ``loss = output["loss"]``
    3. Backward: ``loss.backward()``
    4. Gradient clipping: ``torch.nn.utils.clip_grad_norm_()``
    5. Optimizer step: ``optimizer.step()``
    6. Scheduler step (if provided)
    7. Validation every epoch
    8. Save checkpoint if dev F1 improves
    9. Early stopping if no improvement for ``patience`` epochs
    
    Checkpoint Contents
    -------------------
    Saved to ``checkpoint_dir/best_model.pt``:
    
    .. code-block:: python
    
        {
            "epoch": int,
            "model_state_dict": OrderedDict,
            "optimizer_state_dict": Dict,
            "best_f1": float,
            "label_to_id": Dict[str, int],
            "id_to_label": Dict[int, str],
            "config": {
                "vocab_size": int,
                "num_labels": int,
                "lstm_hidden": int,
                "use_bert": bool,
                # ... model hyperparams
            }
        }
    
    Example:
        >>> from ner.model import NERModel
        >>> from ner.evaluate import evaluate_model
        >>> 
        >>> model = NERModel(vocab_size=10228, ...)
        >>> optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
        >>> scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10)
        >>> 
        >>> history = train_model(
        ...     model=model,
        ...     train_loader=train_loader,
        ...     dev_loader=dev_loader,
        ...     optimizer=optimizer,
        ...     num_epochs=30,
        ...     device=torch.device("cuda"),
        ...     scheduler=scheduler,
        ...     patience=3,
        ... )
        >>> print(f"Best F1: {history["best_f1"]:.4f}")
    """
    # Import here to avoid circular dependency
    from ner.evaluate import evaluate_model

    if num_epochs < 1:
        raise ValueError(f"num_epochs must be >= 1, got {num_epochs}")
    
    # Create checkpoint directory
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = Path(checkpoint_dir) / "best_model.pt"
    
    # Move model to device
    model.to(device)
    
    # Training history
    train_losses = []
    dev_f1_scores = []
    # Ensure the first epoch always counts as an "improvement" and saves a checkpoint.
    best_f1 = float("-inf")
    best_epoch = 0
    patience_counter = 0
    
    logger.info("=" * 70)
    logger.info("Starting training")
    logger.info("=" * 70)
    logger.info(f"Device: {device}")
    logger.info(f"Epochs: {num_epochs}")
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Dev batches: {len(dev_loader)}")
    logger.info(f"Gradient clipping: {max_grad_norm}")
    logger.info(f"Early stopping patience: {patience}")
    logger.info(f"Checkpoint directory: {checkpoint_dir}")
    logger.info("=" * 70)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    logger.info(f"Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
    logger.info("=" * 70)
    
    for epoch in range(num_epochs):
        # ============================================================ #
        # Training Phase                                               #
        # ============================================================ #
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            is_dual_stream = "subword_input_ids" in batch

            # Labels are always word-level in this codebase (Step 5)
            labels = batch["labels"].to(device)                # (B, W)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            if not is_dual_stream:
                word_input_ids = batch["input_ids"].to(device)           # (B, W)
                attention_mask = batch["attention_mask"].to(device)      # (B, W)

                output = model(
                    word_input_ids=word_input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            else:
                word_input_ids = batch["word_input_ids"].to(device)      # (B, W)
                subword_input_ids = batch["subword_input_ids"].to(device)  # (B, S)
                attention_mask = batch["attention_mask"].to(device)      # (B, S) subword mask
                word_ids = batch.get("word_ids", None)                   # list-of-lists

                output = model(
                    word_input_ids=word_input_ids,
                    subword_input_ids=subword_input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    word_ids=word_ids,
                )
            
            loss = output["loss"]  # Scalar tensor
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            # Optimizer step
            optimizer.step()
            
            # Accumulate loss
            epoch_loss += loss.item()
            num_batches += 1
            
            # Log every 10% of batches
            if (batch_idx + 1) % max(1, len(train_loader) // 10) == 0:
                avg_loss = epoch_loss / num_batches
                logger.info(
                    f"Epoch {epoch+1}/{num_epochs} | "
                    f"Batch {batch_idx+1}/{len(train_loader)} | "
                    f"Loss: {avg_loss:.4f}"
                )
        
        # Scheduler step (after epoch)
        if scheduler is not None:
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
            logger.info(f"Learning rate: {current_lr:.6f}")
        
        # Average training loss
        avg_train_loss = epoch_loss / num_batches
        train_losses.append(avg_train_loss)
        
        # ============================================================ #
        # Validation Phase                                             #
        # ============================================================ #
        logger.info("-" * 70)
        logger.info(f"Evaluating on dev set (epoch {epoch+1})")
        
        dev_metrics = evaluate_model(
            model=model,
            dataloader=dev_loader,
            device=device,
            id_to_label=id_to_label,
        )
        
        dev_f1 = dev_metrics["f1"]
        dev_f1_scores.append(dev_f1)
        
        logger.info(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Dev P: {dev_metrics['precision']:.4f} | "
            f"Dev R: {dev_metrics['recall']:.4f} | "
            f"Dev F1: {dev_f1:.4f}"
        )
        
        # ============================================================ #
        # Checkpointing                                                #
        # ============================================================ #
        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_epoch = epoch + 1
            patience_counter = 0
            
            # Save checkpoint
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_f1": best_f1,
                "label_to_id": label_to_id,
                "id_to_label": id_to_label,
                "config": {
                    "vocab_size": model.embedding.num_embeddings if hasattr(model, "embedding") else None,
                    "num_labels": model.crf.crf.num_labels if hasattr(model, "crf") else None,
                    "lstm_hidden": model.lstm.hidden_size if hasattr(model, "lstm") else None,
                    "use_bert": model.use_bert if hasattr(model, "use_bert") else False,
                },
            }
            
            torch.save(checkpoint, checkpoint_path)
            logger.info(f" New best F1: {best_f1:.4f} | Checkpoint saved to {checkpoint_path}")
        else:
            patience_counter += 1
            logger.info(
                f"No improvement (patience: {patience_counter}/{patience})"
            )
        
        # ============================================================ #
        # Early Stopping                                               #
        # ============================================================ #
        if patience_counter >= patience:
            logger.info("=" * 70)
            logger.info(f"Early stopping triggered at epoch {epoch+1}")
            logger.info(f"Best F1: {best_f1:.4f} at epoch {best_epoch}")
            logger.info("=" * 70)
            break
        
        logger.info("=" * 70)
    
    # Training complete
    logger.info("Training complete")
    logger.info(f"Best epoch: {best_epoch}")
    logger.info(f"Best dev F1: {best_f1:.4f}")
    if checkpoint_path.is_file():
        logger.info(f"Checkpoint saved: {checkpoint_path}")
    else:
        logger.warning("No checkpoint file was created at %s", checkpoint_path)
    
    return {
        "best_epoch": best_epoch,
        "best_f1": best_f1,
        "train_losses": train_losses,
        "dev_f1_scores": dev_f1_scores,
    }


# ================================================================== #
# Model Loading                                                      #
# ================================================================== #

def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Load model checkpoint and restore training state.
    
    Args:
        checkpoint_path: Path to saved checkpoint file.
        model: NERModel instance (must match saved architecture).
        optimizer: Optional optimizer to restore state.
        device: Device to load model onto.
    
    Returns:
        Checkpoint dictionary containing:
        
        .. code-block:: python
        
            {
                "epoch": int,
                "best_f1": float,
                "label_to_id": Dict[str, int],
                "id_to_label": Dict[int, str],
                "config": Dict[str, Any],
            }
    
    Example:
        >>> model = NERModel(vocab_size=10228, ...)
        >>> checkpoint = load_checkpoint("ner/checkpoints/best_model.pt", model)
        >>> print(f"Loaded model from epoch {checkpoint["epoch"]}")
        >>> print(f"Best F1: {checkpoint["best_f1"]:.4f}")
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    logger.info(f"Checkpoint loaded from {checkpoint_path}")
    logger.info(f"Epoch: {checkpoint['epoch']}")
    logger.info(f"Best F1: {checkpoint['best_f1']:.4f}")
    
    return checkpoint


# ================================================================== #
# Smoke Test                                                         #
# ================================================================== #

if __name__ == "__main__":
    logger.info("=== train.py smoke test ===")
    
    # Test seed setting
    set_seed(42)
    x1 = torch.randn(3, 3)
    set_seed(42)
    x2 = torch.randn(3, 3)
    assert torch.allclose(x1, x2), "Seed setting failed"
    logger.info(" Seed setting works (deterministic random generation)")
    
    logger.info("\n=== train.py smoke test passed ===")
