import re
from pathlib import Path
from typing import Dict, List

import fitz


def extract_pdf_pages(pdf_path: str) -> List[Dict]:
    """
    Extract text from each page of a PDF.

    The text is cleaned by:
    1. Joining words separated by a line-break hyphen.
    2. Normalizing whitespace.

    Returns:
        A list containing the page number and its extracted text.
    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    pages = []

    with fitz.open(pdf_path) as doc:

        for page_number, page in enumerate(doc, start=1):

            page_text = page.get_text("text")

            # Join words separated by a line-break hyphen.
            page_text = re.sub(
                r"(?<=\w)-\s*\n\s*(?=\w)",
                "",
                page_text
            )

            # Normalize whitespace.
            page_text = re.sub(
                r"\s+",
                " ",
                page_text
            ).strip()

            if page_text:
                pages.append({
                    "page": page_number,
                    "text": page_text
                })

    return pages