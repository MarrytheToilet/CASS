"""Compile the selected TikZ graph and export the diagram and editable slide."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import fitz
from slide import as_slide

SOURCE = Path(__file__).resolve().parent


def render(dest, pdf=None):
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if pdf is None:
            subprocess.run([sys.executable, "tikz/measure.py"], cwd=SOURCE, check=True)
            subprocess.run(
                [
                    "xelatex",
                    "-halt-on-error",
                    "-interaction=nonstopmode",
                    f"-output-directory={tmp}",
                    "cass-overview.tex",
                ],
                cwd=SOURCE,
                check=True,
            )
            pdf = work / "cass-overview.pdf"
        with fitz.open(pdf) as d:
            page = d[0]
            assert len(d) == 1 and not page.get_images()
            labels = " ".join(page.get_text().split())
            for label in (
                "Build the library",
                "Propose the last step",
                "Find the first step",
                "Yerevan",
            ):
                assert label in labels, f"Figure 1 is missing {label!r}"
            as_slide(page, work / "cass-overview.pptx")
            if dest == SOURCE.parents[1] / "paper/figures":
                preview = SOURCE.parents[1] / "figures/fig1_overview.png"
                width = 2200
            else:
                preview = dest / "cass-overview.png"
                width = 3400
            scale = width / page.rect.width
            page.get_pixmap(matrix=fitz.Matrix(scale, scale)).save(work / preview.name)
        if pdf.resolve() != dest / "cass-overview.pdf":
            shutil.copyfile(pdf, dest / "cass-overview.pdf")
        shutil.copyfile(work / "cass-overview.pptx", dest / "cass-overview.pptx")
        preview.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(work / preview.name, preview)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument(
        "--pdf",
        type=Path,
        help="Publish an already compiled graph without changing its PDF bytes.",
    )
    args = cli.parse_args()
    render(args.directory, args.pdf)
