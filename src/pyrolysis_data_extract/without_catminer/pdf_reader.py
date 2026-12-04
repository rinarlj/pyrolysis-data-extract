import re

import fitz


def read_pdf(path):

    pages = []

    with fitz.open(path) as doc:

        for number, page in enumerate(
            doc,
            start=1,
        ):

            text = page.get_text("text")

            # Remove hyphenation between lines.
            text = re.sub(
                r"(?<=\w)-\s*\n\s*(?=\w)",
                "",
                text,
            )

            # Normalize whitespace.
            text = re.sub(
                r"\s+",
                " ",
                text,
            ).strip()

            if not text:
                continue

            # Extract tables when possible.
            try:

                for table in page.find_tables().tables:

                    text += "\n\nTABLE:\n"

                    text += "\n".join(
                        " | ".join(
                            str(cell or "")
                            for cell in row
                        )
                        for row in table.extract()
                    )

            except Exception as error:

                print(
                    "Table detection failed on page",
                    number,
                    error,
                )

            pages.append({
                "page": number,
                "text": text,
            })

    return pages