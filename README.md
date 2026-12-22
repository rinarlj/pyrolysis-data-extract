# Pyrolysis data extraction

Extracts 9 characteristics of plastic pyrolysis experiments from PDF papers,
using CatMiner with a local LLM (Qwen3-4B-Instruct, 4-bit).

## Requirements
- Linux with an NVIDIA GPU (tested on an A100 40 GB)
- Python 3.13
- Internet access on the first run (model and tokenizer data download)

## Install
Install [uv](https://docs.astral.sh/uv/), then:
```bash
git clone --recurse-submodules <URL-OF-THIS-REPO>
cd <REPO-FOLDER>
uv sync
```
[CatMiner](https://github.com/benjww/CatMiner) (BSD-3) is included unmodified as a git submodule
in `external/CatMiner`. If that folder is empty: `git submodule update --init`.

## Run
Put the PDFs in `data/pdfs/`, then:
```bash
uv run python run.py
```
Options: `--pdf-dir`, `--out-dir`, `--redo`.

## Output (`results/`)
- `results.xlsx`, `all_papers.csv`: all papers together
- `<paper>.csv`: one table per paper
- `<paper>_raw.csv`: raw CatMiner records, to trace each value to its sentence

`N/R` means not reported. Check the `Comment` column before using a value.

## Code
| File in `src/pyrolysis_extract/` | Role |
|---|---|
| `llm.py` | local model and client |
| `pdf.py` | PDF to sentences |
| `extraction.py` | CatMiner prompts and pipeline |
| `cleaning.py` | cleaning, merging, checks |
| `export.py` | Excel formatting |
