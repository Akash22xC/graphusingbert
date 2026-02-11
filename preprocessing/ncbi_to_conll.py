"""NCBI PubTator to CoNLL-TSV converter.

Converts NCBI Disease Corpus (PubTator format) to CoNLL-style
tab-separated files with BIO tagging for NER.

Input format (PubTator):
    PMID|t|Title text
    PMID|a|Abstract text
    PMID<TAB>start<TAB>end<TAB>mention<TAB>type<TAB>ID

Output format (CoNLL TSV):
    token<TAB>BIO-label
    (blank line between sentences)

Usage:
    python preprocessing/ncbi_to_conll.py
"""

import logging
import os
import re
from typing import List, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Type aliases                                                        #
# ------------------------------------------------------------------ #
Annotation = Tuple[int, int, str]  # (start_char, end_char, entity_type)
Document = Tuple[str, List[Annotation]]  # (full_text, annotations)

ENTITY_LABEL = "Disease"  # unified label for all NCBI subtypes


# ------------------------------------------------------------------ #
# Parsing                                                              #
# ------------------------------------------------------------------ #
def parse_pubtator(path: str) -> List[Document]:
    """Parse an NCBI PubTator corpus file into documents.

    Args:
        path: Path to the PubTator ``.txt`` file.

    Returns:
        List of (full_text, annotations) tuples.
    """
    with open(path, "r", encoding="utf-8") as fh:
        raw = fh.read()

    blocks: List[str] = [
        b.strip() for b in raw.strip().split("\n\n") if b.strip()
    ]
    documents: List[Document] = []

    for block in blocks:
        lines = block.split("\n")
        title: str = ""
        abstract: str = ""
        annotations: List[Annotation] = []

        for line in lines:
            if "|t|" in line:
                title = line.split("|t|", 1)[1]
            elif "|a|" in line:
                abstract = line.split("|a|", 1)[1]
            else:
                parts = line.split("\t")
                if len(parts) >= 5:
                    start = int(parts[1])
                    end = int(parts[2])
                    annotations.append((start, end, ENTITY_LABEL))

        # PubTator offsets: title<space>abstract  (title len + 1)
        full_text = title + " " + abstract if abstract else title
        documents.append((full_text, annotations))

    logger.info("Parsed %d documents from %s", len(documents), path)
    return documents


# ------------------------------------------------------------------ #
# Sentence splitting                                                   #
# ------------------------------------------------------------------ #
def _simple_sentence_split(text: str) -> List[Tuple[int, int]]:
    """Split text into sentence spans via regex heuristics.

    Returns:
        List of (start_offset, end_offset) character spans.
    """
    spans: List[Tuple[int, int]] = []
    for m in re.finditer(r"[^.!?]*[.!?]+\s*|[^.!?]+$", text):
        s = m.start()
        segment = text[s : m.end()].strip()
        if segment:
            spans.append((s, s + len(segment)))
    if not spans:
        spans.append((0, len(text)))
    return spans


# ------------------------------------------------------------------ #
# Tokeniser                                                            #
# ------------------------------------------------------------------ #
def _tokenize_with_offsets(
    text: str,
) -> List[Tuple[str, int, int]]:
    """Whitespace + punctuation-aware tokeniser tracking char offsets.

    Returns:
        List of (token_string, start_char, end_char).
    """
    tokens: List[Tuple[str, int, int]] = []
    for m in re.finditer(r"\S+", text):
        word = m.group()
        base = m.start()
        # sub-tokenise punctuation from alphanumeric runs
        for sub in re.finditer(r"[A-Za-z0-9\-']+|[^A-Za-z0-9\-']", word):
            real_start = base + sub.start()
            real_end = base + sub.end()
            tokens.append((sub.group(), real_start, real_end))
    return tokens


# ------------------------------------------------------------------ #
# BIO tagging                                                          #
# ------------------------------------------------------------------ #
def _assign_bio_tags(
    tokens: List[Tuple[str, int, int]],
    annotations: List[Annotation],
) -> List[str]:
    """Assign BIO tags to tokens based on character-level annotations.

    Args:
        tokens: List of (token, start_char, end_char).
        annotations: List of (start_char, end_char, entity_type).

    Returns:
        List of BIO-label strings aligned with *tokens*.
    """
    labels: List[str] = ["O"] * len(tokens)
    sorted_anns = sorted(annotations, key=lambda a: a[0])

    for ann_start, ann_end, etype in sorted_anns:
        first_token = True
        for i, (_, tok_start, tok_end) in enumerate(tokens):
            if tok_start < ann_end and tok_end > ann_start:
                if first_token:
                    labels[i] = f"B-{etype}"
                    first_token = False
                else:
                    labels[i] = f"I-{etype}"
    return labels


# ------------------------------------------------------------------ #
# Document conversion                                                  #
# ------------------------------------------------------------------ #
def convert_document(
    full_text: str,
    annotations: List[Annotation],
) -> List[List[Tuple[str, str]]]:
    """Convert one document to sentences of (token, label) pairs.

    Args:
        full_text: Concatenated title + abstract.
        annotations: Character-level entity annotations.

    Returns:
        List of sentences, each a list of (token, BIO_label).
    """
    sentences: List[List[Tuple[str, str]]] = []
    sent_spans = _simple_sentence_split(full_text)

    for sent_start, sent_end in sent_spans:
        sent_text = full_text[sent_start:sent_end]
        tokens = _tokenize_with_offsets(sent_text)
        if not tokens:
            continue

        # Shift token offsets to document level
        doc_tokens = [
            (tok, sent_start + s, sent_start + e)
            for tok, s, e in tokens
        ]

        # Filter annotations overlapping this sentence
        sent_anns = [
            (s, e, t)
            for s, e, t in annotations
            if s < sent_end and e > sent_start
        ]

        labels = _assign_bio_tags(doc_tokens, sent_anns)
        sentence = [
            (tok, lbl) for (tok, _, _), lbl in zip(doc_tokens, labels)
        ]
        if sentence:
            sentences.append(sentence)

    return sentences


# ------------------------------------------------------------------ #
# TSV writer                                                           #
# ------------------------------------------------------------------ #
def write_conll_tsv(
    documents: List[Document],
    output_path: str,
) -> None:
    """Write documents to a CoNLL-style TSV file.

    Format::

        token<TAB>label
        (blank line between sentences)

    Args:
        documents: List of (full_text, annotations).
        output_path: Destination file path.
    """
    total_tokens = 0
    total_entities = 0
    total_sentences = 0

    with open(output_path, "w", encoding="utf-8") as fh:
        for full_text, annotations in documents:
            sentences = convert_document(full_text, annotations)
            for sentence in sentences:
                for token, label in sentence:
                    fh.write(f"{token}\t{label}\n")
                    total_tokens += 1
                    if label.startswith("B-"):
                        total_entities += 1
                fh.write("\n")
                total_sentences += 1

    logger.info(
        "Wrote %s  ->  %d sentences | %d tokens | %d entities",
        output_path,
        total_sentences,
        total_tokens,
        total_entities,
    )


# ------------------------------------------------------------------ #
# Main                                                                 #
# ------------------------------------------------------------------ #
def main() -> None:
    """Convert all NCBI corpus splits to CoNLL TSV format."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    splits = {
        "train": os.path.join(base_dir, "NCBItrainset_corpus.txt"),
        "dev": os.path.join(base_dir, "NCBIdevelopset_corpus.txt"),
        "test": os.path.join(base_dir, "NCBItestset_corpus.txt"),
    }

    for split_name, source_path in splits.items():
        if not os.path.isfile(source_path):
            logger.warning("Source file not found: %s", source_path)
            continue
        documents = parse_pubtator(source_path)
        output_path = os.path.join(data_dir, f"{split_name}.tsv")
        write_conll_tsv(documents, output_path)

    logger.info("Conversion complete.")


if __name__ == "__main__":
    main()
