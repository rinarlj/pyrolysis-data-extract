from pathlib import Path
from typing import Dict, List

import nltk
import pandas as pd

from nltk.tokenize import sent_tokenize


def tokenize_pages(
    pages: List[Dict],
    language: str = "english"
) -> List[Dict]:
    """
    Split each page's text into sentences.

    Each sentence keeps its original PDF page number.
    """

    # Download the tokenizer resource if it is not installed.
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)

    sentences = []

    for page in pages:

        page_sentences = sent_tokenize(
            page["text"],
            language=language
        )

        for sentence in page_sentences:

            sentence = sentence.strip()

            if sentence:
                sentences.append({
                    "page": page["page"],
                    "sentence": sentence
                })

    return sentences


def save_catminer_input(
    paper_title: str,
    sentences: List[Dict],
    source_dir: str,
    metadata_dir: str,
    paper_id: str = "paper"
) -> Path:
    """
    Save the preprocessed article in CatMiner's expected format.

    Text file:
        Line 1: paper title
        Line 2 onwards: one sentence per line

    Metadata CSV:
        catminer_line_number
        page
        sentence
    """

    source_dir = Path(source_dir)
    metadata_dir = Path(metadata_dir)

    source_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Build CatMiner input.
    catminer_lines = [paper_title]

    for item in sentences:
        catminer_lines.append(item["sentence"])

    output_txt = source_dir / f"{paper_id}.txt"

    output_txt.write_text(
        "\n".join(catminer_lines),
        encoding="utf-8"
    )

    # Preserve the original PDF page information.
    metadata = pd.DataFrame([
        {
            "catminer_line_number": i + 2,
            "page": item["page"],
            "sentence": item["sentence"]
        }
        for i, item in enumerate(sentences)
    ])

    metadata_path = metadata_dir / f"{paper_id}_metadata.csv"

    metadata.to_csv(
        metadata_path,
        index=False
    )

    return output_txt