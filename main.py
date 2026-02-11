"""Project entry point: preprocessing, embeddings, training, evaluation, inference.

This repo primarily implements the NER component of the architecture:
Word2Vec -> BiLSTM + (optional BERT) -> Dynamic Attention Fusion -> CRF.
"""

from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from preprocessing.ncbi_to_conll import main as preprocess_main

from ner.dataset import Vocabulary, build_label_maps, build_dataloader, load_conll
from ner.embeddings import build_embedding_matrix, load_word2vec, train_word2vec
from ner.inference import extract_entities, predict_sentence
from ner.model import NERModel
from ner.tokenizer_utils import load_bert_tokenizer
from ner.train import load_checkpoint, set_seed, train_model
from ner.evaluate import evaluate_model


ROOT = Path(__file__).resolve().parent


def _device(device: str) -> torch.device:
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Requested device=cuda but CUDA is not available.")
    return torch.device(device)


def _load_vocab_and_labels(train_tsv: Path) -> tuple[Vocabulary, Dict[str, int], Dict[int, str]]:
    train_sentences = load_conll(str(train_tsv))
    vocab = Vocabulary.build_from_sentences(train_sentences)
    label_to_id, id_to_label = build_label_maps(train_sentences)
    return vocab, label_to_id, id_to_label


def cmd_preprocess(_: argparse.Namespace) -> None:
    preprocess_main()


def cmd_train_word2vec(args: argparse.Namespace) -> None:
    train_tsv = ROOT / "data" / "train.tsv"
    if not train_tsv.is_file():
        raise SystemExit(f"Missing {train_tsv}. Run: python main.py preprocess")

    sentences = load_conll(str(train_tsv))
    token_lists = [tokens for tokens, _labels in sentences]

    out_path = Path(args.out) if args.out else (ROOT / "data" / "word2vec.model")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train_word2vec(
        token_lists,
        embedding_dim=args.dim,
        window=args.window,
        min_count=args.min_count,
        workers=args.workers,
        epochs=args.epochs,
        seed=args.seed,
        save_path=str(out_path),
    )


def _build_model(
    vocab: Vocabulary,
    label_to_id: Dict[str, int],
    word2vec_model_path: Path,
    use_bert: bool,
    bert_model_name: str,
    dropout: float,
) -> NERModel:
    w2v = load_word2vec(str(word2vec_model_path))
    embedding_matrix = build_embedding_matrix(vocab, w2v, embedding_dim=w2v.wv.vector_size)
    return NERModel(
        vocab_size=len(vocab.token_to_id),
        embedding_matrix=embedding_matrix,
        num_labels=len(label_to_id),
        dropout=dropout,
        use_bert=use_bert,
        bert_model_name=bert_model_name,
    )


def cmd_train_ner(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    train_tsv = ROOT / "data" / "train.tsv"
    dev_tsv = ROOT / "data" / "dev.tsv"
    if not train_tsv.is_file() or not dev_tsv.is_file():
        raise SystemExit("Missing data TSVs. Run: python main.py preprocess")

    vocab, label_to_id, id_to_label = _load_vocab_and_labels(train_tsv)

    w2v_path = Path(args.word2vec) if args.word2vec else (ROOT / "data" / "word2vec.model")
    if not w2v_path.is_file():
        raise SystemExit(f"Missing {w2v_path}. Run: python main.py train-word2vec")

    tokenizer = None
    if args.use_bert:
        tokenizer = load_bert_tokenizer(args.bert_model)

    train_loader = build_dataloader(
        path=str(train_tsv),
        vocab=vocab,
        label_to_id=label_to_id,
        batch_size=args.batch_size,
        shuffle=True,
        max_length=args.max_length,
        use_bert=args.use_bert,
        tokenizer=tokenizer,
    )
    dev_loader = build_dataloader(
        path=str(dev_tsv),
        vocab=vocab,
        label_to_id=label_to_id,
        batch_size=args.batch_size,
        shuffle=False,
        max_length=args.max_length,
        use_bert=args.use_bert,
        tokenizer=tokenizer,
    )

    model = _build_model(
        vocab=vocab,
        label_to_id=label_to_id,
        word2vec_model_path=w2v_path,
        use_bert=args.use_bert,
        bert_model_name=args.bert_model,
        dropout=args.dropout,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = train_model(
        model=model,
        train_loader=train_loader,
        dev_loader=dev_loader,
        optimizer=optimizer,
        num_epochs=args.epochs,
        device=_device(args.device),
        checkpoint_dir=args.checkpoint_dir,
        patience=args.patience,
        label_to_id=label_to_id,
        id_to_label=id_to_label,
    )

    print(f"Best epoch: {history['best_epoch']}")
    print(f"Best dev F1: {history['best_f1']:.4f}")
    print(f"Checkpoint: {Path(args.checkpoint_dir) / 'best_model.pt'}")


def cmd_eval_ner(args: argparse.Namespace) -> None:
    train_tsv = ROOT / "data" / "train.tsv"
    split_tsv = ROOT / "data" / f"{args.split}.tsv"
    if not train_tsv.is_file() or not split_tsv.is_file():
        raise SystemExit("Missing data TSVs. Run: python main.py preprocess")

    vocab, _label_to_id, _id_to_label = _load_vocab_and_labels(train_tsv)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise SystemExit(f"Missing checkpoint: {checkpoint_path}")

    ckpt = torch.load(str(checkpoint_path), map_location=_device(args.device))
    use_bert = bool(ckpt.get("config", {}).get("use_bert", False))
    id_to_label = ckpt.get("id_to_label") or _id_to_label
    label_to_id = ckpt.get("label_to_id") or _label_to_id

    w2v_path = Path(args.word2vec) if args.word2vec else (ROOT / "data" / "word2vec.model")
    if not w2v_path.is_file():
        raise SystemExit(f"Missing {w2v_path}. Run: python main.py train-word2vec")

    tokenizer = load_bert_tokenizer(args.bert_model) if use_bert else None
    loader = build_dataloader(
        path=str(split_tsv),
        vocab=vocab,
        label_to_id=label_to_id,
        batch_size=args.batch_size,
        shuffle=False,
        max_length=args.max_length,
        use_bert=use_bert,
        tokenizer=tokenizer,
    )

    model = _build_model(
        vocab=vocab,
        label_to_id=label_to_id,
        word2vec_model_path=w2v_path,
        use_bert=use_bert,
        bert_model_name=args.bert_model,
        dropout=args.dropout,
    )
    load_checkpoint(str(checkpoint_path), model=model, optimizer=None, device=_device(args.device))

    metrics = evaluate_model(model=model, dataloader=loader, device=_device(args.device), id_to_label=id_to_label)
    print(f"{args.split} token F1: {metrics['f1']:.4f}")
    if "entity_f1" in metrics:
        print(f"{args.split} entity F1: {metrics['entity_f1']:.4f}")

    if getattr(args, "preview", False):
        sentences = load_conll(str(split_tsv))
        if not sentences:
            print("Preview: no sentences found.")
            return

        preview_lines = int(getattr(args, "preview_lines", 8))

        def show(idx: int) -> None:
            real_idx = idx if idx >= 0 else (len(sentences) + idx)
            tokens, gold = sentences[real_idx]
            preds = predict_sentence(
                model=model,
                sentence=tokens,
                vocab=vocab,
                id_to_label=id_to_label,
                tokenizer=tokenizer,
                device=_device(args.device),
            )
            pred_labels = [lbl for _tok, lbl in preds]

            print("")
            print(f"=== Preview {args.split} sentence {real_idx+1}/{len(sentences)} ===")
            print(
                f"Tokens: {len(tokens)} | "
                f"Gold entities: {len(extract_entities(tokens, gold))} | "
                f"Pred entities: {len(extract_entities(tokens, pred_labels))}"
            )

            rows = [f"{t}\tG={g}\tP={p}" for t, g, p in zip(tokens, gold, pred_labels)]
            if len(rows) <= preview_lines * 2:
                for r in rows:
                    print(r)
            else:
                for r in rows[:preview_lines]:
                    print(r)
                print("...")
                for r in rows[-preview_lines:]:
                    print(r)

            gold_ents = extract_entities(tokens, gold)
            pred_ents = extract_entities(tokens, pred_labels)
            print(f"Gold entities (first 5): {gold_ents[:5]}")
            print(f"Pred entities (first 5): {pred_ents[:5]}")

        show(0)
        show(-1)


def cmd_infer(args: argparse.Namespace) -> None:
    train_tsv = ROOT / "data" / "train.tsv"
    if not train_tsv.is_file():
        raise SystemExit("Missing data TSVs. Run: python main.py preprocess")

    vocab, _label_to_id, _id_to_label = _load_vocab_and_labels(train_tsv)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise SystemExit(f"Missing checkpoint: {checkpoint_path}")

    ckpt = torch.load(str(checkpoint_path), map_location=_device(args.device))
    use_bert = bool(ckpt.get("config", {}).get("use_bert", False))
    id_to_label = ckpt.get("id_to_label") or _id_to_label
    label_to_id = ckpt.get("label_to_id") or _label_to_id

    w2v_path = Path(args.word2vec) if args.word2vec else (ROOT / "data" / "word2vec.model")
    if not w2v_path.is_file():
        raise SystemExit(f"Missing {w2v_path}. Run: python main.py train-word2vec")

    tokenizer = load_bert_tokenizer(args.bert_model) if use_bert else None

    model = _build_model(
        vocab=vocab,
        label_to_id=label_to_id,
        word2vec_model_path=w2v_path,
        use_bert=use_bert,
        bert_model_name=args.bert_model,
        dropout=args.dropout,
    )
    load_checkpoint(str(checkpoint_path), model=model, optimizer=None, device=_device(args.device))

    # Minimal tokenization for CLI usage; for proper results use the corpus tokenization.
    tokens = [t for t in args.text.strip().split(" ") if t]
    preds = predict_sentence(
        model=model,
        sentence=tokens,
        vocab=vocab,
        id_to_label=id_to_label,
        tokenizer=tokenizer,
        device=_device(args.device),
    )
    for tok, label in preds:
        print(f"{tok}\t{label}")


def cmd_run_all(args: argparse.Namespace) -> None:
    """Run the end-to-end NER pipeline in one command.

    Steps:
    1) Preprocess PubTator -> CoNLL TSVs
    2) Train Word2Vec -> data/word2vec.model (or custom path)
    3) Train NER -> ner/checkpoints/best_model.pt
    4) Evaluate best checkpoint on dev split
    """
    if args.epochs < 1:
        raise SystemExit(f"--epochs must be >= 1 (got {args.epochs})")
    if args.w2v_epochs < 1:
        raise SystemExit(f"--w2v-epochs must be >= 1 (got {args.w2v_epochs})")

    # Always start from raw inputs by deleting generated artifacts.
    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for p in [
        data_dir / "train.tsv",
        data_dir / "dev.tsv",
        data_dir / "test.tsv",
        Path(args.word2vec),
    ]:
        try:
            if p.is_file():
                p.unlink()
        except OSError:
            pass

    ckpt_dir = Path(args.checkpoint_dir)
    if ckpt_dir.is_dir():
        for pt in ckpt_dir.glob("*.pt"):
            try:
                pt.unlink()
            except OSError:
                pass

    # 1) Preprocess
    cmd_preprocess(args)

    # 2) Word2Vec
    cmd_train_word2vec(
        argparse.Namespace(
            out=args.word2vec,
            dim=args.w2v_dim,
            window=args.w2v_window,
            min_count=args.w2v_min_count,
            workers=args.w2v_workers,
            epochs=args.w2v_epochs,
            seed=args.seed,
        )
    )

    # 3) Train NER
    cmd_train_ner(
        argparse.Namespace(
            use_bert=args.use_bert,
            bert_model=args.bert_model,
            word2vec=args.word2vec,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            dropout=args.dropout,
            patience=args.patience,
            max_length=args.max_length,
            checkpoint_dir=args.checkpoint_dir,
            device=args.device,
            seed=args.seed,
        )
    )

    # 4) Evaluate best checkpoint on dev
    best_ckpt = Path(args.checkpoint_dir) / "best_model.pt"
    if not best_ckpt.is_file():
        raise SystemExit(f"Training did not produce checkpoint: {best_ckpt}")
    cmd_eval_ner(
        argparse.Namespace(
            checkpoint=str(best_ckpt),
            split="dev",
            use_bert=False,  # derived from checkpoint if present
            bert_model=args.bert_model,
            word2vec=args.word2vec,
            batch_size=args.batch_size,
            dropout=args.dropout,
            max_length=args.max_length,
            device=args.device,
            preview=getattr(args, "preview", False),
            preview_lines=getattr(args, "preview_lines", 8),
        )
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="main.py")
    # If no subcommand is provided, we print help (instead of exiting with an error).
    sub = p.add_subparsers(dest="cmd")

    sp = sub.add_parser("preprocess", help="Convert PubTator corpus to CoNLL TSVs in data/")
    sp.set_defaults(func=cmd_preprocess)

    sp = sub.add_parser("train-word2vec", help="Train Word2Vec from data/train.tsv")
    sp.add_argument("--out", default=None, help="Output path (default: data/word2vec.model)")
    sp.add_argument("--dim", type=int, default=300)
    sp.add_argument("--window", type=int, default=5)
    sp.add_argument("--min-count", type=int, default=1)
    sp.add_argument("--workers", type=int, default=4)
    sp.add_argument("--epochs", type=int, default=10)
    sp.add_argument("--seed", type=int, default=42)
    sp.set_defaults(func=cmd_train_word2vec)

    sp = sub.add_parser("train-ner", help="Train NER (word-only or dual-stream BERT fusion)")
    sp.add_argument("--use-bert", action="store_true", help="Enable dual-stream BERT fusion mode")
    sp.add_argument("--bert-model", default="bert-base-uncased")
    sp.add_argument("--word2vec", default=None, help="Path to Word2Vec model (default: data/word2vec.model)")
    sp.add_argument("--epochs", type=int, default=3)
    sp.add_argument("--batch-size", type=int, default=24)
    sp.add_argument("--lr", type=float, default=5e-5)
    sp.add_argument("--dropout", type=float, default=0.1)
    sp.add_argument("--patience", type=int, default=3)
    sp.add_argument("--max-length", type=int, default=None, help="Optional max length (words) to truncate to")
    sp.add_argument("--checkpoint-dir", default=str(ROOT / "ner" / "checkpoints"))
    sp.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    sp.add_argument("--seed", type=int, default=42)
    sp.set_defaults(func=cmd_train_ner)

    sp = sub.add_parser("eval-ner", help="Evaluate a checkpoint on dev/test split")
    sp.add_argument("--checkpoint", required=True)
    sp.add_argument("--split", default="dev", choices=["dev", "test"])
    sp.add_argument("--use-bert", action="store_true", help="(ignored) derived from checkpoint config if present")
    sp.add_argument("--bert-model", default="bert-base-uncased")
    sp.add_argument("--word2vec", default=None)
    sp.add_argument("--batch-size", type=int, default=24)
    sp.add_argument("--dropout", type=float, default=0.1)
    sp.add_argument("--max-length", type=int, default=None)
    sp.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    sp.add_argument("--preview", action="store_true", help="Print a small prediction preview (first/last sentence)")
    sp.add_argument("--preview-lines", type=int, default=8, help="Lines to show from start and end of a sentence")
    sp.set_defaults(func=cmd_eval_ner)

    sp = sub.add_parser("infer", help="Run inference on a space-separated token sequence")
    sp.add_argument("--checkpoint", required=True)
    sp.add_argument("--text", required=True)
    sp.add_argument("--bert-model", default="bert-base-uncased")
    sp.add_argument("--word2vec", default=None)
    sp.add_argument("--dropout", type=float, default=0.1)
    sp.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    sp.set_defaults(func=cmd_infer)

    sp = sub.add_parser("run-all", help="Run preprocess + Word2Vec + NER train + dev eval")
    sp.add_argument("--use-bert", action="store_true", help="Enable dual-stream BERT fusion mode")
    sp.add_argument("--bert-model", default="bert-base-uncased")
    sp.add_argument("--word2vec", default=str(ROOT / "data" / "word2vec.model"))
    sp.add_argument("--epochs", type=int, default=1, help="NER training epochs (default: 1)")
    sp.add_argument("--batch-size", type=int, default=24)
    sp.add_argument("--lr", type=float, default=5e-5)
    sp.add_argument("--dropout", type=float, default=0.1)
    sp.add_argument("--patience", type=int, default=3)
    sp.add_argument("--max-length", type=int, default=None)
    sp.add_argument("--checkpoint-dir", default=str(ROOT / "ner" / "checkpoints"))
    sp.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--w2v-dim", type=int, default=300)
    sp.add_argument("--w2v-window", type=int, default=5)
    sp.add_argument("--w2v-min-count", type=int, default=1)
    sp.add_argument("--w2v-workers", type=int, default=4)
    sp.add_argument("--w2v-epochs", type=int, default=10)
    sp.add_argument("--preview", action="store_true", help="Print a small dev-set prediction preview at the end")
    sp.add_argument("--preview-lines", type=int, default=8, help="Lines to show from start and end of a sentence")
    sp.set_defaults(func=cmd_run_all)

    return p


def main(argv: Optional[list[str]] = None) -> None:
    if argv is None:
        argv = sys.argv[1:]

    parser = build_parser()
    if len(argv) == 0:
        # Default behavior: run the full pipeline.
        cmd_run_all(
            argparse.Namespace(
                use_bert=False,
                bert_model="bert-base-uncased",
                word2vec=str(ROOT / "data" / "word2vec.model"),
                epochs=1,
                batch_size=24,
                lr=5e-5,
                dropout=0.1,
                patience=3,
                max_length=None,
                checkpoint_dir=str(ROOT / "ner" / "checkpoints"),
                device="cpu",
                seed=42,
                w2v_dim=300,
                w2v_window=5,
                w2v_min_count=1,
                w2v_workers=4,
                w2v_epochs=10,
                preview=True,
                preview_lines=8,
            )
        )
        return

    args = parser.parse_args(argv)
    if getattr(args, "cmd", None) is None:
        parser.print_help()
        return
    args.func(args)


if __name__ == "__main__":
    main()
