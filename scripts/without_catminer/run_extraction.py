import argparse
from pathlib import Path

import pandas as pd
import torch

from pyrolysis_data_extract.without_catminer.client import (
    LocalTransformersClient,
)

from pyrolysis_data_extract.without_catminer.model import (
    MODEL_NAME,
    load_model,
)

from pyrolysis_data_extract.without_catminer.pipeline import (
    process_pdf,
)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Extract pyrolysis data from PDFs"
        )
    )

    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path("data/pdfs"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/results"),
    )

    parser.add_argument(
        "--model",
        default=MODEL_NAME,
    )

    parser.add_argument(
        "--redo",
        action="store_true",
        help=(
            "Reprocess PDFs that already "
            "have a result"
        ),
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    pdf_files = sorted(
        path
        for path in args.pdf_dir.glob("*")
        if path.suffix.lower() == ".pdf"
    )

    print(
        len(pdf_files),
        "PDF(s) found",
    )

    if not pdf_files:
        return

    # Load model once for all papers.
    model, tokenizer = load_model(
        args.model
    )

    client = LocalTransformersClient(
        model=model,
        tokenizer=tokenizer,
    )

    tables = []
    status = []

    for i, pdf_path in enumerate(
        pdf_files,
        start=1,
    ):

        output_path = (
            args.output_dir
            / f"{pdf_path.stem}.csv"
        )

        print(
            f"[{i}/{len(pdf_files)}] "
            f"{pdf_path.stem}"
        )

        try:

            dataframe, state = process_pdf(
                pdf_path=pdf_path,
                output_path=output_path,
                client=client,
                model_name=args.model,
                redo=args.redo,
            )

            tables.append(dataframe)

            status.append({
                "PDF": pdf_path.stem,
                "Rows": len(dataframe),
                "Status": state,
            })

        except Exception as error:

            status.append({
                "PDF": pdf_path.stem,
                "Rows": 0,
                "Status": f"FAILED: {error}",
            })

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Combine all paper results.
    if tables:

        all_df = pd.concat(
            tables,
            ignore_index=True,
        )

        all_df.to_csv(
            args.output_dir
            / "all_papers.csv",
            index=False,
        )

    # Save processing status.
    status_df = pd.DataFrame(
        status
    )

    status_df.to_csv(
        args.output_dir
        / "processing_status.csv",
        index=False,
    )

    print(
        status_df.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()