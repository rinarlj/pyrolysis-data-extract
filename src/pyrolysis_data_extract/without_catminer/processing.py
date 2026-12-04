import re


NR = "N/R"

SETUP = [
    "particle_size_mm",
    "mass_g",
    "heating_rate",
    "reactor_type",
]

YIELDS = [
    "solid_pct",
    "oil_wax_pct",
    "gas_pct",
]


COLUMNS = {
    "polymer": "Polymer type",
    "particle_size_mm": "Particle size (mm)",
    "mass_g": "Mass used (g)",
    "temperature_c": "Temperature (°C)",
    "heating_rate": "Heating rate (°C/min)",
    "reactor_type": "Reactor type",
    "solid_pct": "Solid %",
    "oil_wax_pct": "Oil/wax %",
    "gas_pct": "Gas %",
}


def to_number(value):

    if value is None:
        return None

    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    numbers = re.findall(
        r"\d+(?:\.\d+)?",
        str(value).replace(",", "."),
    )

    return (
        max(map(float, numbers))
        if numbers
        else None
    )


def norm_polymer(value):

    if not value:
        return None

    text = str(value).strip()

    key = re.sub(
        r"[^a-z]",
        "",
        text.lower(),
    )

    table = {
        "hdpe": "PE-HD",
        "pehd": "PE-HD",
        "highdensitypolyethylene": "PE-HD",

        "ldpe": "PE-LD",
        "peld": "PE-LD",
        "lowdensitypolyethylene": "PE-LD",

        "polyethylene": "PE",
        "pe": "PE",

        "polypropylene": "PP",
        "pp": "PP",

        "polystyrene": "PS",
        "ps": "PS",

        "pet": "PET",
        "polyethyleneterephthalate": "PET",

        "pvc": "PVC",
        "polyvinylchloride": "PVC",
    }

    return table.get(key, text)


def clean(raw, page):

    row = {
        "polymer": norm_polymer(
            raw.get("polymer")
        ),
        "pages": {page},
    }

    for key in COLUMNS:

        if key == "polymer":
            continue

        value = raw.get(key)

        if key == "reactor_type":

            value = (
                str(value).strip().lower()
                if value
                else None
            )

            if value in (
                "null",
                "none",
                "n/r",
                "",
            ):
                value = None

            row[key] = value

        else:

            value = to_number(value)

            if value is not None:

                if (
                    key in YIELDS
                    and not 0 <= value <= 100
                ):
                    value = None

                elif (
                    key in (
                        "particle_size_mm",
                        "mass_g",
                        "heating_rate",
                    )
                    and value <= 0
                ):
                    value = None

            row[key] = value

    return row


def merge(rows):
    """
    One row per polymer + temperature.

    Setup values are shared when unambiguous.
    Conflicting values are recorded.
    """

    runs = {}
    conflicts = {}

    for row in rows:

        if (
            row["temperature_c"] is None
            or row["polymer"] is None
        ):
            continue

        key = (
            row["polymer"],
            row["temperature_c"],
        )

        if key not in runs:

            runs[key] = {
                **row,
                "pages": set(row["pages"]),
            }

            continue

        target = runs[key]

        target["pages"] |= row["pages"]

        for field in SETUP + YIELDS:

            if target[field] is None:

                target[field] = row[field]

            elif (
                row[field] is not None
                and row[field] != target[field]
            ):

                conflicts.setdefault(
                    key,
                    set(),
                ).add(
                    f"{COLUMNS[field]}: "
                    f"{target[field]} vs {row[field]}"
                )

    for key, target in runs.items():

        for field in SETUP:

            if target[field] is None:

                # First look for values associated
                # with this polymer.
                # Then look for values without polymer.

                for owner in (key[0], None):

                    found = {
                        row[field]
                        for row in rows
                        if (
                            row["polymer"] == owner
                            and row[field] is not None
                        )
                    }

                    if found:

                        if len(found) == 1:
                            target[field] = found.pop()

                        break

        target["conflicts"] = conflicts.get(
            key,
            set(),
        )

    return [
        runs[key]
        for key in sorted(runs)
    ]


def check(row, page_text):

    notes = sorted(
        row.pop("conflicts")
    )

    # Extract numbers from the source text.
    def numbers(pages):

        text = " ".join(
            page_text[page]
            for page in pages
        ).replace(",", ".")

        return {
            float(value)
            for value in re.findall(
                r"\d+(?:\.\d+)?",
                text,
            )
        }

    here = numbers(row["pages"])

    anywhere = numbers(
        page_text
    )

    fields = [
        "particle_size_mm",
        "mass_g",
        "temperature_c",
        "heating_rate",
    ] + YIELDS

    for field in fields:

        # Setup values may be reported
        # on another page.
        seen = (
            anywhere
            if field in SETUP
            else here
        )

        if (
            row[field] is not None
            and row[field] not in seen
        ):

            notes.append(
                f"{COLUMNS[field]} "
                "not found in text"
            )

    # Original project rule:
    # gas = 100 - (solid + oil/wax)
    #
    # This calculation is performed when
    # the reported yields do not sum to 100.

    solid, oil, gas = (
        row[field]
        for field in YIELDS
    )

    if (
        solid is not None
        and oil is not None
    ):

        if (
            gas is None
            or abs(
                solid + oil + gas - 100
            ) > 0.5
        ):

            if solid + oil <= 100:

                row["gas_pct"] = round(
                    100 - solid - oil,
                    2,
                )

                notes.append(
                    "Gas % calculated by difference "
                    f"(reported: {NR if gas is None else gas})"
                )

            else:

                notes.append(
                    "Solid + Oil/wax > 100"
                )

    return "; ".join(notes)