"""Typography and print settings for the statistical figures."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fonts
from matplotlib.ft2font import FT2Font

from transfer import ROOT

PAPER = ROOT / "paper"
META = {"CreationDate": None, "ModDate": None}
INK, MUTED, RULE = "#202326", "#41474B", "#DBDEDF"
COLORS = ("#AD5325", "#237868", "#245D90", "#795387")
MARKS = ("o", "^", "D", "s")
TEAL, RUST, BLUE = COLORS[1], COLORS[0], COLORS[2]
TIMES = "Times New Roman"

mpl.rcParams.update({"pdf.fonttype": 42, "font.family": TIMES, "font.size": 9,
                     "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#686D70", "axes.linewidth": .55,
                     "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.major.width": .55, "ytick.major.width": .55})


@lru_cache(maxsize=1)
def load_times() -> None:
    """Accept installed fonts or a local directory. Reject silent substitutions."""
    folder = Path(os.environ.get("TNR_FONT_DIR", "~/.cache/eeg-benchmark/fonts")).expanduser()
    if folder.is_dir():
        for filename in sorted(folder.iterdir()):
            if filename.suffix.lower() in {".ttf", ".otf"}:
                fonts.fontManager.addfont(filename)
    for weight in ("normal", "bold"):
        prop = fonts.FontProperties(family=[TIMES], weight=weight)
        try:
            font = FT2Font(fonts.findfont(prop, fallback_to_default=False))
        except ValueError as exc:
            raise RuntimeError(f"Install {TIMES} or set TNR_FONT_DIR to its font directory.") from exc
        if font.family_name != TIMES or ("bold" in font.style_name.lower()) != (weight == "bold"):
            raise RuntimeError(f"Missing {TIMES} {weight} font. Check TNR_FONT_DIR.")


def paper_figure(figsize: tuple[float, float]) -> plt.Figure:
    load_times()
    return plt.figure(figsize=figsize)
