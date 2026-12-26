"""Compile the three editable diagrams. Optionally compare them inside a local paper."""

from pathlib import Path
import shutil
import argparse
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import fitz

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[2] / "paper"
CAPS = {
    "graph": r"The pink blocks in (b) mark candidate final skills. In (c), the solid path looks up the capital before taking its initial. Dashed arrows show alternatives.",
    "paths": r"Only one of 160 paths beats the direct loss and hits at least three answers. Its intermediate cities explain all four initials and supply a rule for the new query.",
    "matrix": r"Each row in (c) tests one of the five final skills in (b). Dots mark single steps. Only one of 160 paths beats the direct loss and predicts at least three answers.",
}


def run(args, folder):
    proc = subprocess.run(
        args, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    if proc.returncode:
        raise RuntimeError(proc.stdout[-1700:])


def preview(out, pages=False):
    out = out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for name in CAPS:
            flag = "" if name == "graph" else "\\def\\show" + name + "{1}"
            run(
                [
                    "xelatex",
                    "-halt-on-error",
                    "-interaction=nonstopmode",
                    "-jobname=" + name,
                    "-output-directory=" + tmp,
                    flag + r"\input{overview.tex}",
                ],
                HERE,
            )
            pdf = t / (name + ".pdf")
            with fitz.open(pdf) as doc:
                assert len(doc) == 1 and not doc[0].get_images()
                assert (
                    abs(doc[0].rect.width - 649.13) < 0.1
                    and abs(doc[0].rect.height - 263.62) < 0.1
                )
                doc[0].get_pixmap(matrix=fitz.Matrix(3.5, 3.5)).save(
                    out / (name + ".png")
                )
            shutil.copy2(pdf, out / pdf.name)
        if pages:
            full = fitz.open()
            with fitz.open(PAPER / "main.pdf") as orig:
                full.insert_pdf(orig, from_page=1, to_page=1, links=False)
                count = len(orig)
            src = (PAPER / "main.tex").read_text()
            for entry in [
                "acmart.cls",
                "tables",
                "references.bib",
                "figures",
                "ACM-Reference-Format.bst",
            ]:
                (t / entry).symlink_to(PAPER / entry)
            shutil.copyfile(PAPER / "main.pdf", out / "main-graph.pdf")
            for name, cap in CAPS.items():
                if name == "graph":
                    continue
                s = src.replace("figures/cass-overview.pdf", name + ".pdf")
                b = s.index(r"\caption{", s.index("{" + name + ".pdf}"))
                e = s.index("\n", b)
                s = (
                    s[:b]
                    + r"\caption{A measured \method{} decision on Llama-3.1-8B (seed 20). "
                    + cap
                    + "}"
                    + s[e:]
                )
                for ext in ("bbl", "aux", "out"):
                    shutil.copy2(PAPER / ("main." + ext), t / ("main." + ext))
                (t / "main.tex").write_text(s)
                run(
                    [
                        "pdflatex",
                        "-halt-on-error",
                        "-interaction=nonstopmode",
                        "main.tex",
                    ],
                    t,
                )
                with fitz.open(t / "main.pdf") as doc:
                    assert len(doc) == count
                    assert all("??" not in page.get_text() for page in doc)
                    assert any(
                        i == 9 and n == "References" for _, n, i in doc.get_toc()
                    )
                    full.insert_pdf(doc, from_page=1, to_page=1, links=False)
            toc = []
            labels = [
                "Selected   /   Candidate graph",
                "Alternative   /   Worked examples",
                "Alternative   /   Loss matrix",
            ]
            for page, title in zip(full, labels, strict=True):
                page.insert_text(
                    (54, 33),
                    title,
                    fontname="hebo",
                    fontsize=10,
                    color=(0.05, 0.34, 0.66),
                )
                toc.append([1, title, page.number + 1])
            full.set_toc(toc)
            full.save(out / "comparison.pdf", garbage=4, deflate=True)
    with ZipFile(out / "figure-1-tex.zip", "w", compression=ZIP_DEFLATED) as z:
        for f in [*sorted(HERE.glob("*.tex")), HERE / "README.md"]:
            z.write(f, arcname="figure-1/" + f.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--pages", action="store_true")
    args = p.parse_args()
    preview(args.out, args.pages)
