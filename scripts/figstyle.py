"""House style shared by every figure script (scientific-plot-designer rules).

Thick outer frame, thinner lines inside, bold text, no grid, colors by role.
Every figure is 13 in wide, so the same font size looks the same in all of them.
"""
import matplotlib.pyplot as plt  # type: ignore
from matplotlib import font_manager  # type: ignore
from matplotlib.patches import Rectangle  # type: ignore

PALETTE = {
    "primary": "#1f5fbf",    # main series
    "accent": "#e8702a",     # highlighted miss
    "secondary": "#0f9d83",  # second series that works
    "tertiary": "#6a4ce2",   # extra series
    "ref": "#cc2222",        # targets, tolerances and limits
    "dark": "#1a1a1a",       # frames, edges, text
    "soft": "#a6a6a6",       # de-emphasized
    "soft_dark": "#6e6e6e",  # de-emphasized, second shade
}
FIG_WIDTH = 13.0  # in
TITLE_FS, TEXT_FS = 20, 16  # pt
FRAME_LW, SERIES_LW, REF_LW, EDGE_LW, LEGEND_LW = 2.4, 2.6, 2.0, 1.6, 1.2  # pt

_installed = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in _installed)
plt.rcParams["font.weight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["mathtext.default"] = "regular"  # keeps log-axis exponents in the same bold font


def full_frame(ax):
    """Replace the four spines with one thick, square-cornered frame."""
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, edgecolor=PALETTE["dark"],
                           linewidth=FRAME_LW, joinstyle="miter", clip_on=False, zorder=10))


def style_axes(ax, title="", xlabel="", ylabel=""):
    """Title, labels, ticks and frame for a data panel."""
    ax.set_title(title, fontsize=TITLE_FS, pad=12)
    ax.set_xlabel(xlabel, fontsize=TEXT_FS)
    ax.set_ylabel(ylabel, fontsize=TEXT_FS)
    ax.tick_params(which="major", width=FRAME_LW, length=6, labelsize=TEXT_FS)
    ax.tick_params(which="minor", length=0)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight("bold")
    ax.grid(False)
    full_frame(ax)


def framed_legend(ax, *args, **kwargs):
    """Legend with a thin dark frame and bold text."""
    legend = ax.legend(*args, frameon=True, fancybox=False, framealpha=1.0,
                       prop={"weight": "bold", "size": TEXT_FS}, **kwargs)
    legend.get_frame().set_edgecolor(PALETTE["dark"])
    legend.get_frame().set_linewidth(LEGEND_LW)
    legend.set_zorder(9)
    return legend
