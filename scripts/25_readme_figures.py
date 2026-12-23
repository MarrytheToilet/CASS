"""Export the paper figures (paper/figures/*.pdf) as README PNGs in figures/.

    python scripts/25_readme_figures.py [cass-overview skills results ...]

Rasterizes each vector figure with pdftocairo so the README always shows exactly
what the paper shows. Full-width figures are rendered 2400 px wide, single-column
figures 1400 px wide, on a white background.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "paper" / "figures"
DST = ROOT / "figures"

# paper figure -> (README file name, width in px)
FIGURES = {
    "cass-overview": ("fig1_overview", 2400),
    "skills": ("fig2_skills", 2400),
    "results": ("fig3_results", 1400),
    "compound": ("fig4_compound", 1400),
    "states": ("fig5_hidden_states", 2400),
    "ablation": ("figA_ablation_intervals", 1400),
    "models": ("figA_cross_model", 1400),
}


def main():
    if shutil.which("pdftocairo") is None:
        sys.exit("pdftocairo (poppler-utils) is required")
    DST.mkdir(exist_ok=True)
    selected = sys.argv[1:] or list(FIGURES)
    unknown = set(selected) - FIGURES.keys()
    if unknown:
        sys.exit(f"Unknown figures {sorted(unknown)}. Choose from {list(FIGURES)}")
    for src in selected:
        dst, width = FIGURES[src]
        pdf = SRC / f"{src}.pdf"
        subprocess.run(["pdftocairo", "-q", "-png", "-singlefile", "-scale-to-x", str(width),
                        "-scale-to-y", "-1", str(pdf), str(DST / dst)], check=True)
        print("wrote", DST / f"{dst}.png")


if __name__ == "__main__":
    main()
