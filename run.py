"""Extract pyrolysis data from every PDF in a folder."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "data" / "pdfs")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--redo", action="store_true", help="process PDFs that already have a result")
    args = parser.parse_args()

    pdf_files = sorted(p for p in args.pdf_dir.glob("*") if p.suffix.lower() == ".pdf")
    if not pdf_files:
        sys.exit(f"No PDF found in {args.pdf_dir}")
    print(len(pdf_files), "PDF(s) found")

    # heavy imports after the argument checks
    import nltk
    import pandas as pd
    import torch
    from pyrolysis_extract.llm import load_client

    nltk.download("punkt_tab")
    client = load_client()

    from pyrolysis_extract.export import export_excel
    from pyrolysis_extract.extraction import extract_with_catminer
    from pyrolysis_extract.pdf import prepare_pdf

    work_dir = args.out_dir / "text"
    work_dir.mkdir(parents=True, exist_ok=True)

    tables, status = [], []
    for i, path in enumerate(pdf_files, start=1):
        name = path.stem
        out = args.out_dir / f"{name}.csv"
        print(f"[{i}/{len(pdf_files)}] {name}")
        try:
            if out.exists() and not args.redo:
                df = pd.read_csv(out, keep_default_na=False)
                state = "loaded from earlier run"
            else:
                txt = work_dir / f"{name}.txt"
                pages, sentences = prepare_pdf(path, name, txt)
                df = extract_with_catminer(txt, client, sentences, pages, name, str(out))
                state = "ok"
            tables.append(df)
            status.append({"PDF": name, "Rows": len(df), "Status": state})
        except Exception as e:   # one bad PDF does not stop the others
            status.append({"PDF": name, "Rows": 0, "Status": f"FAILED: {e}"})
            torch.cuda.empty_cache()

    if tables:
        all_df = pd.concat(tables, ignore_index=True)
        all_df.to_csv(args.out_dir / "all_papers.csv", index=False)
        export_excel(all_df, args.out_dir / "results.xlsx")
    print(pd.DataFrame(status).to_string(index=False))


if __name__ == "__main__":
    main()
