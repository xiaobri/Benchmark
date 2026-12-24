"""Cross-hospital F1 profiles for the eight examples in Figure 5."""
from __future__ import annotations

from dataclasses import dataclass
from shutil import copyfile

import matplotlib as mpl
import numpy as np
from matplotlib.patches import Circle

from figure_style import INK, META, MUTED, PAPER, RULE, paper_figure, plt
from transfer import SITENAMES, SITES, check, read
from tuning import summaries

PANELS = ("cpubone_b2", "efficientvim_m1", "medgnn", "elm",
          "cbramod", "brainpro", "labram", "leaf_instruct")
AXES = ("xiehe", *SITES)
LABELS = ("Xiehe (val.)", *SITENAMES)
BASE, TUNED = "#D25438", "#1684B1"
STYLE = ((BASE, "o", (0, (2.8, 1.4))), (TUNED, "s", "solid"))
WIDTH, HEIGHT = 486, 296
RADIUS, LIMIT = 35.5, 70


@dataclass(frozen=True)
class Profile:
    label: str
    scores: np.ndarray  # rows: original and tuned, columns: Xiehe and the four external sites

    @property
    def change(self) -> np.ndarray:
        return self.scores[1] - self.scores[0]

    @property
    def external(self) -> str:
        delta = self.change[1:]
        return f"{signed(delta.mean())} pp  ·  {np.count_nonzero(delta > 0)}/4 sites"


def signed(value: float) -> str:
    return f"{value:+.2f}".replace("-", "−")


def profiles() -> dict[str, Profile]:
    """Keep all eligible configurations for the counts reported in the text."""
    rows, hospitals = summaries()
    baseline = {(r["model"], r["site"]): float(r["mean"])
                for r in read("distributions") if r["metric"] == "f1"}
    tuned = {(r["model"], r["site"]): r["f1"] for r in hospitals}
    results = {}
    for row in rows:
        model = row["model"]
        values = 100 * np.array([[baseline[model, h] for h in AXES],
                                 [row["f1"], *(tuned[model, h] for h in SITES)]])
        profile = Profile(row["label"], values)
        check(np.allclose(values[:, 1:].mean(axis=1),
                          [100*row["baseline_external_f1"], 100*row["external_f1"]],
                          rtol=0, atol=1e-6), (model, "Table 2 four-site F1"))
        results[model] = profile
    return results


def panel(ax: plt.Axes, index: int, data: Profile) -> None:
    row, column = divmod(index, 4)
    x, y = (column + .5) * WIDTH/4, HEIGHT - 57 - row*135
    center = np.array([x, y])
    theta = np.pi/2 - np.arange(len(AXES)) * 2*np.pi/len(AXES)
    unit = np.column_stack([np.cos(theta), np.sin(theta)])
    check(0 <= data.scores.min() and data.scores.max() <= LIMIT, data.label)

    for level in range(10, LIMIT + 1, 10):
        outer = level == LIMIT
        ax.add_patch(Circle(center, RADIUS*level/LIMIT, fill=False,
                            ec="#747E84" if outer else "#BDC5C9",
                            lw=.56 if outer else .38,
                            ls="solid" if outer else (0, (2, 2))))
    for v in unit:
        ax.plot(*np.vstack([center, center + RADIUS*v]).T, color="#A6AFB5", lw=.48)
    for level in (30, 50):
        position = center + RADIUS*level/LIMIT * np.array([-.745, .667])
        ax.text(*position, str(level), size=6.85, color="#59636B", va="center", ha="center",
                bbox=dict(boxstyle="square,pad=.01", fc="white", ec="none"))

    for i, (color, marker, line) in enumerate(STYLE):
        points = center + RADIUS * unit * data.scores[i, :, None] / LIMIT
        loop = np.vstack([points, points[0]])
        ax.fill(*loop.T, color=color, alpha=.13, lw=0, zorder=2)
        ax.plot(*loop.T, color=color, ls=line, lw=1.15, zorder=3, solid_joinstyle="round")
        ax.plot(*points.T, ls="", marker=marker, ms=3.30, mfc=color,
                mec="white", mew=.42, zorder=4)

    offsets = [(0, 50), (45, 23.5), (35, -33), (-35, -33), (-45, 23.5)]
    for site, (dx, dy), delta in zip(LABELS, offsets, data.change):
        ax.text(x+dx, y+dy, site, ha="center", va="center", fontsize=7.55, weight="bold")
        ax.text(x+dx, y+dy-8, signed(delta), ha="center", va="center", fontsize=7.4,
                color="#12628B" if delta > 0 else "#AB402B")
    ax.text(x, y-53, f"({chr(97+index)}) {data.label}", size=9.6, weight="bold",
            ha="center", va="center", color=INK)
    ax.text(x, y-64, data.external, size=8.45, ha="center", va="center", color=MUTED)


def draw() -> None:
    data = profiles()
    fig = paper_figure((WIDTH/72, HEIGHT/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.set_axis_off()
    for i, model in enumerate(PANELS):
        panel(ax, i, data[model])
    for y in (HEIGHT-130, 29):
        ax.plot([2, WIDTH-2], [y, y], lw=.5, color=RULE)
    for x, (color, marker, line), label in zip(
            (10, 134), STYLE, ("Unified training", "Model-specific tuning")):
        ax.plot([x, x+23], [15, 15], color=color, ls=line, lw=1.35)
        ax.plot(x+11.5, 15, ls="", marker=marker, ms=4.8, mfc=color, mec="white", mew=.45)
        ax.text(x+29, 15, label, fontsize=9.2, va="center")
    ax.text(WIDTH-9, 15, "F1 (%)   ·   0–70 in steps of 10   ·   Changes in pp",
            fontsize=8.7, va="center", ha="right", color=MUTED)
    fig.savefig(PAPER/"tuning_profiles.pdf", metadata=META)
    if (PAPER / "zh").is_dir():
        copyfile(PAPER / "tuning_profiles.pdf", PAPER / "zh/tuning_profiles.pdf")
    fig.savefig(PAPER/"tuning_profiles.png", dpi=400)
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": "tuning_profiles"}):
        svg = PAPER / "tuning_profiles.svg"
        fig.savefig(svg, metadata={"Date": None})
        lines = svg.read_text(encoding="utf-8").splitlines()
        svg.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    draw()
