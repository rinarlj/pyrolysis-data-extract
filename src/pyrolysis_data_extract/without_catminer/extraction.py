import json
import re


FIELD_PROMPT = """
You extract plastic pyrolysis data from one page
of a paper titled "{title}".

Return ONLY a JSON array.
One object per experiment (polymer + temperature)
described on this page.

Keys:
polymer,
particle_size_mm,
mass_g,
temperature_c,
heating_rate,
reactor_type,
solid_pct,
oil_wax_pct,
gas_pct.

Rules:
- Use only values written on this page,
  for THIS study.
  Ignore results cited from other authors.
- Use null when a value is not given.
  Never guess, never calculate,
  never write 0 for missing.
- If the page only describes the setup,
  use null for temperature and yields.
- particle_size_mm in mm
  (for a range give the maximum).
- mass_g in grams.
- temperature_c in °C.
- heating_rate in °C/min.
- oil_wax_pct = liquid/oil/tar/wax yield
  in wt%; add oil and wax if reported separately.
- Return [] if the page has nothing relevant.

PAGE:
{text}
"""


def ask_model(
    client,
    text,
    title,
    model_name,
    max_tokens=1500,
):
    """Ask the model to extract data from one page."""

    response = client.chat.completions.create(
        model=model_name,
        temperature=0,
        max_tokens=max_tokens,
        messages=[
            {
                "role": "user",
                "content": FIELD_PROMPT.format(
                    title=title,
                    text=text,
                ),
            }
        ],
    )

    return response.choices[0].message.content


def parse_json(answer):
    """
    Parse JSON objects individually.

    This allows complete objects to be recovered
    even if the model response is truncated.
    """

    rows = []

    for block in re.findall(
        r"\{[^{}]*\}",
        answer or "",
    ):

        try:
            rows.append(json.loads(block))

        except json.JSONDecodeError:
            pass

    return rows