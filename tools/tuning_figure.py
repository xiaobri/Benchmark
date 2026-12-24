"""Cross-hospital F1 profiles for all 26 Table 2 configurations in Figure 5 and Appendix H."""
from __future__ import annotations

from dataclasses import dataclass
from shutil import copyfile

import matplotlib as mpl
import numpy as np
from matplotlib.patches import Circle

from figure_style import INK, META, MUTED, PAPER, RULE, paper_figure, plt
from transfer import SITENAMES, SITES, check, read
from tuning import summaries

# Order within each group follows Table 2. Arrange the 2 + 10 and 7 + 7
# blocks together so that the overview and the two detailed pages correspond.
GROUPS = (
    ("efficientvim_m1", "cpubone_b2"),
    ("probe_steegformer", "probe_eegpt", "probe_reve", "probe_bsr", "probe_elm",
     "probe_cbramod", "probe_labram", "probe_brainpro", "probe_leaf_instruct",
     "probe_leaf_pretrain"),
    ("tcformer", "lerd", "softshape", "bioformer", "invconv", "medgnn", "medformer"),
    ("cbramod", "brainpro", "labram", "elm", "leaf_instruct", "leaf_pretrain", "reve_base"),
)
HEADINGS = ("ImageNet backbones", "Frozen EEG encoders with linear probes",
            "EEG and time-series classifiers trained from scratch", "Fine-tuned EEG encoders")
AXES = ("xiehe", *SITES)
LABELS = ("Xiehe (val.)", *SITENAMES)
BASE, TUNED = "#D25438", "#1684B1"
STYLE = ((BASE, "o", (0, (2.8, 1.4))), (TUNED, "s", "solid"))
WIDTH, LIMIT = 486, 70
DETAIL_RADIUS = 35.5
THETA = np.pi/2 - np.arange(len(AXES)) * 2*np.pi/len(AXES)
UNIT = np.column_stack([np.cos(THETA), np.sin(THETA)])
TITLE = "#155E62"


@dataclass(frozen=True)
class Profile:
    label: str
    family: str
    scores: np.ndarray  # rows: original and tuned, columns: Xiehe and the four external sites

    @property
    def change(self) -> np.ndarray:
        return self.scores[1] - self.scores[0]

    @property
    def external(self) -> str:
        delta = self.change[1:]
        return f"{signed(delta.mean())} pp  ·  {np.count_nonzero(delta > 0)}/4 sites"


def signed(value: float) -> str:
    # Preserve the sign of very small shifts, e.g. LEAF-Pretrain in Xi'an.
    digits = 3 if 0 < abs(value) < .005 else 2
    return f"{value:+.{digits}f}".replace("-", "−")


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
        profile = Profile(row["label"], row["family"], values)
        check(np.allclose(values[:, 1:].mean(axis=1),
                          [100*row["baseline_external_f1"], 100*row["external_f1"]],
                          rtol=0, atol=1e-6), (model, "Table 2 four-site F1"))
        results[model] = profile
    roster = [model for group in GROUPS for model in group]
    check(len(set(roster)) == len(roster) == len(results) and set(roster) == set(results),
          "Figure 5 roster")
    for group in GROUPS:
        family = results[group[0]].family
        check(tuple(m for m, p in results.items() if p.family == family) == group, family)
    return results


def canvas(height: int) -> tuple[plt.Figure, plt.Axes]:
    fig = paper_figure((WIDTH/72, height/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, height))
    ax.set_axis_off()
    return fig, ax


def change_color(delta: float) -> str:
    return "#12628B" if delta > 0 else "#AB402B" if delta < 0 else MUTED


def radar(ax: plt.Axes, x: float, y: float, data: Profile, *, compact: bool) -> None:
    center = np.array([x, y])
    radius = 18.7 if compact else DETAIL_RADIUS
    for level in range(10, LIMIT + 1, 10):
        outer = level == LIMIT
        ax.add_patch(Circle(center, radius*level/LIMIT, fill=False,
                            ec="#747E84" if outer else "#C6CED1",
                            lw=.5 if outer else (.32 if compact else .4),
                            ls="solid" if outer else (0, (1.4, 1.3))))
    for v in UNIT:
        ax.plot(*np.vstack([center, center + radius*v]).T, color="#A6AFB5",
                lw=.34 if compact else .48)
    check(0 <= data.scores.min() and data.scores.max() <= LIMIT, data.label)
    # A smaller blue square keeps the orange circle visible when the two overlap.
    sizes = (2.4, 1.7) if compact else (3.5, 2.5)
    widths = (1.1, .8) if compact else (1.15, 1.15)
    for i, (color, marker, line) in enumerate(STYLE):
        points = center + radius * UNIT * data.scores[i, :, None] / LIMIT
        loop = np.vstack([points, points[0]])
        ax.fill(*loop.T, color=color, alpha=.16, lw=0, zorder=2)
        ax.plot(*loop.T, color=color, ls=line, lw=widths[i],
                zorder=3, solid_joinstyle="round")
        ax.plot(*points.T, ls="", marker=marker, ms=sizes[i],
                mfc=color, mec="white", mew=.25 if compact else .42, zorder=4)


def legend(ax: plt.Axes, y: float) -> None:
    ax.plot([2, WIDTH-2], [y+10, y+10], lw=.52, color=RULE)
    for x, (color, marker, line), label in zip(
            (8, 129), STYLE, ("Unified training", "Model-specific tuning")):
        ax.plot([x, x+22], [y, y], color=color, ls=line, lw=1.35)
        ax.plot(x+11, y, ls="", marker=marker, ms=4.8, mfc=color, mec="white", mew=.45)
        ax.text(x+28, y, label, fontsize=9.2, va="center")
    ax.text(WIDTH-6, y, "F1 (%)   ·   0–70 in steps of 10   ·   Changes in pp",
            fontsize=8.85, va="center", ha="right", color=MUTED)


def heading(ax: plt.Axes, x: float, y: float, end: float, group: int,
            data: dict[str, Profile], detail: bool = False) -> None:
    members = GROUPS[group]
    n = len(members)
    ax.plot([x, end], [y+7.5, y+7.5], lw=.6, color="#86A7AB")
    ax.text(x, y, f"{HEADINGS[group]}  ({n})", size=10.3 if detail else 9.15,
            weight="bold", color=TITLE, va="center")
    if detail:
        mean_up = sum(data[m].change[1:].mean() > 0 for m in members)
        all_up = sum((data[m].change[1:] > 0).all() for m in members)
        ax.text(end, y, f"Higher four-site mean  {mean_up}/{n}     ·     Higher at all four  {all_up}/{n}",
                ha="right", va="center", fontsize=8.5, color=MUTED)


def overview(data: dict[str, Profile]) -> plt.Figure:
    """Fit every individual model at manuscript width with one shared spoke key."""
    fig, ax = canvas(296)
    col = WIDTH / 7
    heading(ax, 2, 286, 2*col-5, 0, data)
    heading(ax, 2*col+5, 286, WIDTH-2, 1, data)
    ax.plot([2*col]*2, [165, 293.5], lw=.55, color=RULE)
    heading(ax, 2, 152, WIDTH-2, 2, data)
    heading(ax, 2, 80, WIDTH-2, 3, data)
    for group, y, first, count in [(0, 260, 0, 2), (1, 260, 2, 5),
                                   (2, 126, 0, 7), (3, 54, 0, 7)]:
        for i, model in enumerate(GROUPS[group]):
            row, column = divmod(i, count)
            x, cy = (first + column + .5)*col, y - 60*row
            profile = data[model]
            radar(ax, x, cy, profile, compact=True)
            ax.text(x, cy-24.2, profile.label, fontsize=7.6, weight="bold",
                    ha="center", va="center")
            delta = profile.change[1:].mean()
            ax.text(x, cy-32.6, signed(delta), color=change_color(delta),
                    fontsize=8.15, ha="center", va="center")

    # The key occupies the two unfilled slots under the two image models.
    ax.plot([3, 2*col-5], [218, 218], color=RULE, lw=.5)
    origin = np.array([col, 189])
    for v in UNIT:
        start = origin + v*9
        end = origin + v*16.5
        ax.plot(*np.vstack([start, end]).T, color=MUTED, lw=.65)
        ax.plot(*end, color=TITLE, marker="o", ms=2.65)
    ax.text(*origin, "Axes", ha="center", va="center", fontsize=7.8, color=TITLE)
    offsets = [(0, 24), (34, 8), (23, -18), (-28, -18), (-36, 8)]
    for site, (dx, dy) in zip(LABELS, offsets):
        ax.text(*(origin + [dx, dy]), site, ha="center", va="center", fontsize=8.1,
                weight="bold", color=MUTED)
    legend(ax, 6.5)
    return fig


def detail_panel(ax: plt.Axes, x: float, y: float, data: Profile) -> None:
    radar(ax, x, y, data, compact=False)
    for level in (30, 50):
        position = np.array([x, y]) + DETAIL_RADIUS*level/LIMIT * np.array([-.745, .667])
        ax.text(*position, str(level), size=6.85, color="#59636B", va="center", ha="center",
                bbox=dict(boxstyle="square,pad=.01", fc="white", ec="none"))
    offsets = [(0, 50), (45, 23.5), (35, -33), (-35, -33), (-45, 23.5)]
    for site, (dx, dy), delta in zip(LABELS, offsets, data.change):
        ax.text(x+dx, y+dy, site, ha="center", va="center", fontsize=7.55, weight="bold")
        ax.text(x+dx, y+dy-8, signed(delta), ha="center", va="center", fontsize=7.4,
                color=change_color(delta))
    ax.text(x, y-52, data.label, size=9.6, weight="bold", ha="center", va="center")
    ax.text(x, y-62.5, data.external, size=8.45, ha="center", va="center", color=MUTED)


def detail_page(data: dict[str, Profile], page: int) -> plt.Figure:
    fig, ax = canvas(562)
    header_y = 552
    layouts = (((0, (2,)), (1, (4, 3, 3))), ((2, (4, 3)), (3, (4, 3))))
    for group, row_sizes in layouts[page]:
        heading(ax, 3, header_y, WIDTH-3, group, data, detail=True)
        y = header_y - 63
        check(sum(row_sizes) == len(GROUPS[group]), "Appendix H layout")
        members = iter(GROUPS[group])
        for count in row_sizes:
            for j in range(count):
                detail_panel(ax, (j+.5)*WIDTH/count, y, data[next(members)])
            y -= 127
        header_y = y + 48
    legend(ax, 9)
    return fig


def save(fig: plt.Figure, name: str) -> None:
    pdf = PAPER / f"{name}.pdf"
    fig.savefig(pdf, metadata=META)
    if (PAPER / "zh").is_dir():
        copyfile(pdf, PAPER / "zh" / pdf.name)
    fig.savefig(PAPER / f"{name}.png", dpi=400)
    with mpl.rc_context({"svg.fonttype": "none", "svg.hashsalt": name}):
        svg = PAPER / f"{name}.svg"
        fig.savefig(svg, metadata={"Date": None})
        lines = svg.read_text(encoding="utf-8").splitlines()
        svg.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
    plt.close(fig)


def draw() -> None:
    data = profiles()
    save(overview(data), "tuning_profiles")
    save(detail_page(data, 0), "tuning_profiles_vision_probes")
    save(detail_page(data, 1), "tuning_profiles_scratch_finetune")


if __name__ == "__main__":
    draw()
