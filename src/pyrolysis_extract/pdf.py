"""PDF -> page texts and CatMiner input file."""
import re
from pathlib import Path

import nltk
import pymupdf
from nltk.tokenize import sent_tokenize


def prepare_pdf(path, title, txt_path):
    """PDF -> page texts + CatMiner input file (title, then one sentence per line)."""
    pages, sentences = [], []
    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", page.get_text("text"))
            text = re.sub(r"\s+", " ", text).strip()
            if not text:
                continue
            pages.append({"page": number, "text": text})
            sentences += [{"page": number, "sentence": s.strip()}
                          for s in sent_tokenize(text) if s.strip()]
    if not sentences:
        raise ValueError("no text found (scanned PDF? needs OCR)")
    Path(txt_path).write_text("\n".join([title] + [s["sentence"] for s in sentences]), encoding="utf-8")
    return pages, sentences
