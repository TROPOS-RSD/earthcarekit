import matplotlib.patheffects as pe
from matplotlib.axes import Axes
from matplotlib.text import Text

from ...color import Color, ColorLike


def add_shade_to_text(
    t: Text,
    alpha: float = 0.8,
    linewidth: float = 3,
    color: ColorLike | None = None,
) -> Text:
    """Applies a shaded stroke effect around a Matplotlib text object.

    Args:
        t: Text object to modify.
        alpha: Stroke opacity; defaults to 0.8.
        linewidth: Stroke width; defaults to 3.
        color: Stroke color; defaults to "white".

    Returns:
        The text object with the stroke effect applied.
    """

    if color is None:
        color = Color(t.get_color()).get_best_bw_contrast_color()
    else:
        color = Color.from_optional(color)

    ax = t.axes
    if isinstance(ax, Axes):
        # Create new copy of existing text to prevent original text to be
        # baked onto axes to preserve embedded text in exports (e.g., PDFs).
        t2 = ax.text(
            t.get_position()[0],
            t.get_position()[1],
            t.get_text(),
            color=color,
            alpha=0,
            transform=t.get_transform(),
            ha=t.get_horizontalalignment(),
            va=t.get_verticalalignment(),
            fontproperties=t.get_fontproperties(),
            fontsize=t.get_fontsize(),
            rotation=t.get_rotation(),
            clip_on=t.get_clip_on(),
            zorder=t.get_zorder() - 0.05,
        )
        t2.set_path_effects([pe.withStroke(linewidth=linewidth, foreground=color, alpha=alpha)])
    else:
        t.set_path_effects([pe.withStroke(linewidth=linewidth, foreground=color, alpha=alpha)])

    return t
