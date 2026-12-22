# ===== Cleaning, merging and checking rules from the data structure =====
import json, re, os
import pandas as pd

NR = "N/R"   # not reported (never 0 for missing data)
SETUP = ["particle_size_mm", "mass_g", "heating_rate", "reactor_type"]
YIELDS = ["solid_pct", "oil_wax_pct", "gas_pct"]
COLUMNS = {"polymer": "Polymer type", "particle_size_mm": "Particle size (mm)",
           "mass_g": "Mass used (g)", "temperature_c": "Temperature (°C)",
           "heating_rate": "Heating rate (°C/min)", "reactor_type": "Reactor type",
           "solid_pct": "Solid %", "oil_wax_pct": "Oil/wax %", "gas_pct": "Gas %"}

def to_number(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    nums = re.findall(r"\d+(?:\.\d+)?", str(v).replace(",", "."))
    return max(map(float, nums)) if nums else None   # range -> max

def norm_polymer(v):
    if not v:
        return None
    s = str(v).strip()
    k = re.sub(r"[^a-z]", "", s.lower())
    table = {"hdpe": "PE-HD", "pehd": "PE-HD", "highdensitypolyethylene": "PE-HD",
             "ldpe": "PE-LD", "peld": "PE-LD", "lowdensitypolyethylene": "PE-LD",
             "polyethylene": "PE", "pe": "PE", "polypropylene": "PP", "pp": "PP",
             "polystyrene": "PS", "ps": "PS", "pet": "PET", "polyethyleneterephthalate": "PET",
             "pvc": "PVC", "polyvinylchloride": "PVC"}
    return table.get(k, s)

def clean(raw, page):
    row = {"polymer": norm_polymer(raw.get("polymer")), "pages": {page}}
    for key in COLUMNS:
        if key == "polymer":
            continue
        v = raw.get(key)
        if key == "reactor_type":
            v = str(v).strip().lower() if v else None
            row[key] = None if v in ("null", "none", "n/r", "") else v
        else:
            v = to_number(v)
            if v is not None and ((key in YIELDS and not 0 <= v <= 100) or
                                  (key in ("particle_size_mm", "mass_g", "heating_rate") and v <= 0)):
                v = None
            row[key] = v
    return row

def merge(rows):
    """One row per polymer + temperature; setup values are shared when unambiguous."""
    runs, conflicts = {}, {}
    for r in rows:
        if r["temperature_c"] is None or r["polymer"] is None:
            continue
        key = (r["polymer"], r["temperature_c"])
        if key not in runs:
            runs[key] = {**r, "pages": set(r["pages"])}
            continue
        t = runs[key]
        t["pages"] |= r["pages"]
        for f in SETUP + YIELDS:
            if t[f] is None:
                t[f] = r[f]
            elif r[f] is not None and r[f] != t[f]:
                conflicts.setdefault(key, set()).add(f"{COLUMNS[f]}: {t[f]} vs {r[f]}")
    for key, t in runs.items():
        for f in SETUP:
            if t[f] is None:
                # values for this polymer first, then values given with no polymer
                for owner in (key[0], None):
                    found = {r[f] for r in rows if r["polymer"] == owner and r[f] is not None}
                    if found:
                        if len(found) == 1:
                            t[f] = found.pop()
                        break
        t["conflicts"] = conflicts.get(key, set())
    return [runs[k] for k in sorted(runs)]

def check(row, page_text):
    notes = sorted(row.pop("conflicts"))
    # flag numbers that are not literally on the source pages (possible hallucination)
    def numbers(pages):
        text = " ".join(page_text[p] for p in pages).replace(",", ".")
        return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)}
    here, anywhere = numbers(row["pages"]), numbers(page_text)
    for f in ["particle_size_mm", "mass_g", "temperature_c", "heating_rate"] + YIELDS:
        seen = anywhere if f in SETUP else here   # setup values may come from another page
        if row[f] is not None and row[f] not in seen:
            notes.append(f"{COLUMNS[f]} not found in text")
    # spreadsheet rule: if sum != 100, gas = 100 - (solid + oil/wax)
    s, o, g = (row[f] for f in YIELDS)
    if s is not None and o is not None:
        if g is None or abs(s + o + g - 100) > 0.5:
            if s + o <= 100:
                row["gas_pct"] = round(100 - s - o, 2)
                notes.append(f"Gas % calculated by difference (reported: {NR if g is None else g})")
            else:
                notes.append("Solid + Oil/wax > 100")
    return "; ".join(notes)
