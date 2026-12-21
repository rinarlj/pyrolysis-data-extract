from pathlib import Path

import pandas as pd

from pyrolysis_extraction.config import load_config
from pyrolysis_extraction.pdf_processing import extract_pdf_pages
from pyrolysis_extraction.text_processing import (
    tokenize_pages,
    save_catminer_input
)
from pyrolysis_extraction.model import load_local_model
from pyrolysis_extraction.catminer_runner import run_catminer


def run_pipeline(
    pdf_path: str,
    config_path: str = "configs/config.yaml",
    paper_title: str = None
):
    """
    Execute the complete plastic pyrolysis extraction pipeline.

    Steps:
        1. Extract PDF pages.
        2. Tokenize pages into sentences.
        3. Generate CatMiner input and page metadata.
        4. Load the local Qwen model.
        5. Run the original CatMiner extraction workflow.
        6. Load and return the extraction records.
    """

    config = load_config(config_path)

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    paper_id = pdf_path.stem

    if paper_title is None:
        paper_title = paper_id

    paths = config["paths"]

    # --------------------------------------------------
    # Step 1: PDF processing
    # --------------------------------------------------

    print("\n[1/5] Extracting PDF pages...")

    pages = extract_pdf_pages(str(pdf_path))

    print("Pages containing text:", len(pages))

    # --------------------------------------------------
    # Step 2: Sentence tokenization
    # --------------------------------------------------

    print("\n[2/5] Tokenizing sentences...")

    sentences = tokenize_pages(pages)

    print("Number of sentences:", len(sentences))

    # --------------------------------------------------
    # Step 3: Generate CatMiner input
    # --------------------------------------------------

    print("\n[3/5] Preparing CatMiner input...")

    source_dir = paths["catminer_input_dir"]
    metadata_dir = paths["metadata_dir"]

    output_txt = save_catminer_input(
        paper_title=paper_title,
        sentences=sentences,
        source_dir=source_dir,
        metadata_dir=metadata_dir,
        paper_id=paper_id
    )

    print("CatMiner input:", output_txt)

    # --------------------------------------------------
    # Step 4: Load Qwen
    # --------------------------------------------------

    print("\n[4/5] Loading local Qwen model...")

    model_name = config["model"]["name"]

    client = load_local_model(model_name)

    print("Model loaded:", model_name)

    # --------------------------------------------------
    # Step 5: Run original CatMiner
    # --------------------------------------------------

    print("\n[5/5] Running CatMiner extraction...")

    records_path = paths["records_file"]

    run_catminer(
        source_dir=source_dir,
        client=client,
        config=config,
        record_path=records_path
    )

    # --------------------------------------------------
    # Load results
    # --------------------------------------------------

    results = pd.read_csv(records_path)

    print("\nExtraction completed.")
    print("Records saved to:", records_path)

    return results