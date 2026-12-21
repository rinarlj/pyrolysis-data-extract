import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"

# Check GPU availability
assert torch.cuda.is_available(), "Please enable a GPU in Colab."

print("GPU:", torch.cuda.get_device_name(0))

# 4-bit quantization
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quantization_config,
    device_map="auto",
    torch_dtype=torch.float16
)

model.eval()

print("Model loaded successfully:", MODEL_NAME)

import os
os.environ["model"] = MODEL_NAME

from types import SimpleNamespace
import torch


class LocalTransformersClient:

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

        # Mimic the OpenAI client interface expected by CatMiner
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                create=self.create_completion
            )
        )

    def create_completion(
        self,
        model=None,
        messages=None,
        temperature=0,
        max_tokens=100,
        **kwargs
    ):

        # Convert conversation messages into a Qwen prompt
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.model.device)

        input_tokens = inputs["input_ids"].shape[1]

        # Generate response locally
        with torch.inference_mode():

            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Extract only newly generated tokens
        output_ids = generated[0][input_tokens:]

        answer = self.tokenizer.decode(
            output_ids,
            skip_special_tokens=True
        ).strip()

        # Return an OpenAI-compatible response structure
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=answer
                    )
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=input_tokens,
                completion_tokens=len(output_ids)
            )
        )

client = LocalTransformersClient(
    model=model,
    tokenizer=tokenizer
)

print("Local client initialized successfully.")

import json, re, os
import pandas as pd

NR = "N/R"   # not reported (never 0 for missing data)
SETUP = ["particle_size_mm", "mass_g", "heating_rate", "reactor_type"]
YIELDS = ["solid_pct", "oil_wax_pct", "gas_pct"]
COLUMNS = {"polymer": "Polymer type", "particle_size_mm": "Particle size (mm)",
           "mass_g": "Mass used (g)", "temperature_c": "Temperature (°C)",
           "heating_rate": "Heating rate (°C/min)", "reactor_type": "Reactor type",
           "solid_pct": "Solid %", "oil_wax_pct": "Oil/wax %", "gas_pct": "Gas %"}

FIELD_PROMPT = """You extract plastic pyrolysis data from one page of a paper titled "{title}".
Return ONLY a JSON array. One object per experiment (polymer + temperature) described on this page.
Keys: polymer, particle_size_mm, mass_g, temperature_c, heating_rate, reactor_type, solid_pct, oil_wax_pct, gas_pct.
Rules:
- Use only values written on this page, for THIS study. Ignore results cited from other authors.
- Use null when a value is not given. Never guess, never calculate, never write 0 for missing.
- If the page only describes the setup, use null for temperature and yields.
- particle_size_mm in mm (for a range give the maximum). mass_g in grams.
- temperature_c in °C, heating_rate in °C/min.
- oil_wax_pct = liquid/oil/tar/wax yield in wt%; add oil and wax if reported separately.
- Return [] if the page has nothing relevant.

PAGE:
{text}
"""

def ask_model(client, text, title):
    r = client.chat.completions.create(
        model=os.environ["model"], temperature=0, max_tokens=1500,
        messages=[{"role": "user", "content": FIELD_PROMPT.format(title=title, text=text)}])
    return r.choices[0].message.content

def parse_json(answer):
    """Read each {...} object separately, so a truncated answer keeps its complete rows."""
    out = []
    for block in re.findall(r"\{[^{}]*\}", answer or ""):
        try:
            out.append(json.loads(block))
        except json.JSONDecodeError:
            pass
    return out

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

def extract_fields(client, pages, title, record_path):
    all_rows, page_text = [], {}
    for p in pages:
        page_text[p["page"]] = p["text"]
        answer = ask_model(client, p["text"], title)
        found = parse_json(answer)
        print(f"page {p['page']}: {len(found)} item(s)")
        all_rows += [clean(x, p["page"]) for x in found]
    records = []
    for row in merge(all_rows):
        comment = check(row, page_text)
        rec = {label: (NR if row[f] is None else row[f]) for f, label in COLUMNS.items()}
        rec.update({"Pages": ";".join(map(str, sorted(row["pages"]))),
                    "Comment": comment, "Study": title})
        records.append(rec)
    df = pd.DataFrame(records, columns=list(COLUMNS.values()) + ["Pages", "Comment", "Study"])
    df.to_csv(record_path, index=False)   # overwrites: no duplicated header rows
    return df
import glob, os, re
import fitz
import pandas as pd

PDF_DIR = "/content/pdfs"          # put all your PDFs here
OUT_DIR = "/content/results"
REDO = False                       # True = process again PDFs that already have a result

def read_pdf(path):
    pages = []
    with fitz.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", page.get_text("text"))
            text = re.sub(r"\s+", " ", text).strip()
            if not text:
                continue
            try:   # keep table layout in addition to the plain text
                for t in page.find_tables().tables:
                    text += "\n\nTABLE:\n" + "\n".join(
                        " | ".join(str(c or "") for c in row) for row in t.extract())
            except Exception as e:
                print("  table detection failed on page", number, e)
            pages.append({"page": number, "text": text})
    return pages

os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
pdf_files = sorted(p for p in glob.glob(os.path.join(PDF_DIR, "*")) if p.lower().endswith(".pdf"))
print(len(pdf_files), "PDF(s) found")

tables, status = [], []
for i, path in enumerate(pdf_files, start=1):
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(OUT_DIR, name + ".csv")
    print(f"[{i}/{len(pdf_files)}] {name}")
    try:
        if os.path.exists(out) and not REDO:
            df = pd.read_csv(out, keep_default_na=False)
            state = "loaded from earlier run"
        else:
            pages = read_pdf(path)
            if not pages:
                raise ValueError("no text found (scanned PDF? needs OCR)")
            df = extract_fields(client, pages, name, out)
            state = "ok"
        tables.append(df)
        status.append({"PDF": name, "Rows": len(df), "Status": state})
    except Exception as e:      # one bad PDF does not stop the others
        status.append({"PDF": name, "Rows": 0, "Status": f"FAILED: {e}"})
        torch.cuda.empty_cache()

if tables:
    all_df = pd.concat(tables, ignore_index=True)
    all_df.to_csv(os.path.join(OUT_DIR, "all_papers.csv"), index=False)
    display(all_df)
display(pd.DataFrame(status))
