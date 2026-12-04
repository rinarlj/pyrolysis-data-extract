from pathlib import Path

import pandas as pd

from .extraction import (
    ask_model,
    parse_json,
)

from .processing import (
    COLUMNS,
    NR,
    check,
    clean,
    merge,
)

from .pdf_reader import read_pdf


def extract_fields(
    client,
    pages,
    title,
    record_path,
    model_name,
):

    all_rows = []
    page_text = {}

    # Extract data page by page.
    for page in pages:

        page_number = page["page"]

        page_text[page_number] = (
            page["text"]
        )

        answer = ask_model(
            client,
            page["text"],
            title,
            model_name,
        )

        found = parse_json(answer)

        print(
            f"page {page_number}: "
            f"{len(found)} item(s)"
        )

        all_rows += [
            clean(item, page_number)
            for item in found
        ]

    records = []

    # Merge and validate extracted rows.
    for row in merge(all_rows):

        comment = check(
            row,
            page_text,
        )

        record = {
            label: (
                NR
                if row[field] is None
                else row[field]
            )
            for field, label in COLUMNS.items()
        }

        record.update({
            "Pages": ";".join(
                map(
                    str,
                    sorted(row["pages"]),
                )
            ),
            "Comment": comment,
            "Study": title,
        })

        records.append(record)

    dataframe = pd.DataFrame(
        records,
        columns=(
            list(COLUMNS.values())
            + [
                "Pages",
                "Comment",
                "Study",
            ]
        ),
    )

    # Ensure output directory exists.
    Path(record_path).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        record_path,
        index=False,
    )

    return dataframe


def process_pdf(
    pdf_path,
    output_path,
    client,
    model_name,
    redo=False,
):

    pdf_path = Path(pdf_path)
    output_path = Path(output_path)

    # Reuse an existing result if available.
    if (
        output_path.exists()
        and not redo
    ):

        dataframe = pd.read_csv(
            output_path,
            keep_default_na=False,
        )

        return (
            dataframe,
            "loaded from earlier run",
        )

    pages = read_pdf(
        pdf_path
    )

    if not pages:

        raise ValueError(
            "No text found "
            "(scanned PDF? OCR may be needed)"
        )

    dataframe = extract_fields(
        client=client,
        pages=pages,
        title=pdf_path.stem,
        record_path=output_path,
        model_name=model_name,
    )

    return dataframe, "ok"