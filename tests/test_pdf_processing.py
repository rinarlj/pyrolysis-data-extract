import pytest

from pyrolysis_data_extract.pdf_processing import (
    clean_page_text,
    extract_pdf_pages
)


def test_clean_page_text():
    text = "Polypropy-\nlene was used.\n\nTemperature: 300 °C."

    result = clean_page_text(text)

    assert result == "Polypropylene was used. Temperature: 300 °C."


def test_clean_page_text_empty():
    assert clean_page_text("") == ""


def test_extract_pdf_pages_file_not_found():
    with pytest.raises(FileNotFoundError):
        extract_pdf_pages("nonexistent.pdf")