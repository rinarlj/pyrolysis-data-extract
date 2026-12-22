"""The 9 characteristics, using CatMiner's multi-turn pipeline."""
import re

import pandas as pd

import catmining.multiturn as mt

from .cleaning import COLUMNS, NR, check, clean, merge, norm_polymer

# your pyrolysis prompts, set on the module CatMiner actually reads
mt.prompt1 = 'Answer "Yes" or "No" only. Does the following text contain a value of {property}?\n\n'
mt.prompt2 = 'Extract all values of {property} explicitly reported in the following sentence. Use only information present in the sentence. If the information is not present, type "None". Preserve numerical values, units, ranges and modifiers. If multiple values are reported, return them as a semicolon-separated list. Do not include explanations or additional text.\n\n'
mt.prompt3 = '\nPlease identify the polymer(s) or plastic feedstock(s) associated\nwith a {property} value of {property_value}.\n\nReturn only the polymer or feedstock name(s), separated by semicolons.\nDo not return catalysts, supports, or other materials.\n\nIf the feedstock associated with this specific value cannot be\nidentified from the passage, return "None".\n\nDo not use a full sentence. Base your answer only on the following passage:\n'
mt.prompt4 = 'What is the {operating_condition} associated with\n              the {property} value of {property_value} for {material}?\n              If none is given, please say "None".\n              Modifiers such as >, <, ≈, —, and ~ are allowed.\n              Do not use a full sentence and base your answer only\n              on the following passage:\n\n              '

# CatMiner property -> (our field, words a sentence must contain to be examined)
YIELD_PROPS = {
    "solid or char residue yield": ("solid_pct", ["solid", "Solid", "residue", "Residue", "char"]),
    "oil, liquid or wax yield": ("oil_wax_pct", ["oil", "Oil", "liquid", "Liquid", "wax", "Wax", "tar "]),
    "gas yield": ("gas_pct", ["gas", "Gas"]),
}
SETUP_PROPS = {
    "plastic particle size": ("particle_size_mm", ["particle", "Particle", "pellet", "size of", " mm"]),
    "mass of plastic sample": ("mass_g", [" g ", " g of", "gram", "mass of", "weight of"]),
    "heating rate": ("heating_rate", ["heating rate", "Heating rate", "/min", "min−1", "min-1"]),
    "reactor type": ("reactor_type", ["reactor", "Reactor"]),
}
# operating conditions asked for every yield value (name in prompt -> field)
CONDITIONS = {"pyrolysis temperature in °C": "temperature_c", "heating rate in °C/min": "heating_rate"}
POLYMERS = {"PE", "PE-HD", "PE-LD", "PP", "PS", "PET", "PVC"}


def run_catminer(file_path, client, prop, phrases, conditions):
    target = {
        "Properties": [{"Name": prop, "Required Phrases": phrases,
                        "Context Params": {"Bounds": [2, 0], "Title": True}}],
        "Operating Conditions": [{"Name": c, "Required Phrases": [""],
                                  "Context Params": {"Bounds": [6, 0], "Title": False}}
                                 for c in conditions],
    }
    records, in_tkn, out_tkn = mt.default(str(file_path), client, target, "OpenAI",
                                          log_bool=False, SYSPROMPT=False,
                                          FOLLOWUP=[], IPS=False, CHAT=True)
    print(f"{prop}: input tokens {in_tkn}, output tokens {out_tkn}")
    return pd.DataFrame(records)


def known(value):
    return value is not None and str(value).strip(' ."\'').lower() not in ("", "none", "null", "error")


def polymer_of(material):
    name = norm_polymer(str(material).strip(' ."\''))
    return name if name in POLYMERS else None


def extract_with_catminer(file_path, client, sentence_pages, pages, title, record_path):
    page_of = {s["sentence"].strip(): s["page"] for s in sentence_pages}
    page_text = {p["page"]: p["text"] for p in pages}
    rows, raw = [], []

    for prop, (field, phrases) in {**YIELD_PROPS, **SETUP_PROPS}.items():
        is_yield = prop in YIELD_PROPS
        df = run_catminer(file_path, client, prop, phrases, list(CONDITIONS) if is_yield else [])
        raw.append(df)
        for rec in df.to_dict("records"):
            value = rec["Property Value"]
            if not known(value):
                continue
            if is_yield and "%" not in value and not re.fullmatch(r"[\s~≈<>]*[\d.,]+\s*(wt\.?)?\s*", value):
                continue   # e.g. a temperature returned as a yield
            found = {"polymer": rec["Material"], field: value}
            if is_yield:
                for i, cond_field in enumerate(CONDITIONS.values(), start=1):
                    answer = rec[f"Operating Condition {i} Value"]
                    if known(answer):
                        found[cond_field] = answer
            if field == "mass_g" and re.search(r"/\s*(min|h)|kg", value):
                continue   # feed rates and kg are not converted automatically
            row = clean(found, page_of[rec["Sentence"].strip()])
            row["polymer"] = polymer_of(rec["Material"])   # None = applies to no specific polymer
            rows.append(row)

    # keep every raw CatMiner record, so each final number can be traced to its sentence
    pd.concat(raw, ignore_index=True).to_csv(record_path.replace(".csv", "_raw.csv"), index=False)

    records = []
    for row in merge(rows):
        comment = check(row, page_text)
        rec = {label: (NR if row[f] is None else row[f]) for f, label in COLUMNS.items()}
        rec.update({"Pages": ";".join(map(str, sorted(row["pages"]))), "Comment": comment, "Study": title})
        records.append(rec)
    table = pd.DataFrame(records, columns=list(COLUMNS.values()) + ["Pages", "Comment", "Study"])
    table.to_csv(record_path, index=False)
    return table
