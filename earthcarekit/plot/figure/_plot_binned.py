from typing import Any, Literal, overload

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import FillBetweenPolyCollection
from matplotlib.lines import Line2D
from numpy.typing import ArrayLike

from ...color import Color, ColorLike
from ...typing import LineStyle


@overload
def plot_binned(
    ax: Axes,
    values: ArrayLike,
    edges: ArrayLike,
    step: bool = ...,
    color: ColorLike | None = ...,
    linewidth: float | None = ...,
    linestyle: LineStyle = ...,
    fill: Literal[True] = True,
    plot_kwargs: dict[str, Any] | None = ...,
    fill_kwargs: dict[str, Any] | None = ...,
) -> tuple[Line2D, FillBetweenPolyCollection]: ...
@overload
def plot_binned(
    ax: Axes,
    values: ArrayLike,
    edges: ArrayLike,
    step: bool = ...,
    color: ColorLike | None = ...,
    linewidth: float | None = ...,
    linestyle: LineStyle = ...,
    fill: Literal[False] = False,
    plot_kwargs: dict[str, Any] | None = ...,
    fill_kwargs: dict[str, Any] | None = ...,
) -> tuple[Line2D, None]: ...
@overload
def plot_binned(
    ax: Axes,
    values: ArrayLike,
    edges: ArrayLike,
    step: bool = ...,
    color: ColorLike | None = ...,
    linewidth: float | None = ...,
    linestyle: LineStyle = ...,
    fill: bool = ...,
    plot_kwargs: dict[str, Any] | None = ...,
    fill_kwargs: dict[str, Any] | None = ...,
) -> tuple[Line2D, FillBetweenPolyCollection | None]: ...
def plot_binned(
    ax: Axes,
    values: ArrayLike,
    edges: ArrayLike,
    step: bool = False,
    color: ColorLike | None = None,
    linewidth: float | None = None,
    linestyle: LineStyle = "solid",
    fill: bool = True,
    plot_kwargs: dict[str, Any] | None = None,
    fill_kwargs: dict[str, Any] | None = None,
) -> tuple[Line2D, FillBetweenPolyCollection | None]:
    """Plot binned values as a line, optionally as a step function, with optional fill.

    Args:
        ax: Axes to plot on.
        values: Bin values, shape `(n,)`.
        edges: Bin edges, shape `(n + 1,)`.
        step: If True, draw a step function; otherwise bin centers.
        plot_kwargs: Extra keyword arguments passed to `ax.plot()`.
        fill_kwargs: Extra keyword arguments passed to `ax.fill_between()`.

    Returns:
        The line artist created by `ax.plot()` and the polygon collection filling the area under the line.
    """
    edges = np.asarray(edges)
    values = np.asarray(values)

    plot_kwargs = dict(plot_kwargs or {})
    plot_kwargs.setdefault("color", color if color is None else Color(color))
    plot_kwargs.setdefault("linewidth", linewidth)
    plot_kwargs.setdefault("linestyle", linestyle)

    if step:
        x = edges
        y = np.append(values, values[-1])
        plot_kwargs.setdefault("solid_capstyle", "butt")
        plot_kwargs.setdefault("solid_joinstyle", "miter")
        plot_kwargs.setdefault("drawstyle", "steps-post")
        fill_x = np.repeat(edges, 2)[1:-1]
        fill_y = np.repeat(values, 2)
    else:
        x = 0.5 * (edges[:-1] + edges[1:])
        y = values
        fill_x, fill_y = x, y

    (line,) = ax.plot(x, y, **plot_kwargs)

    if not fill:
        return line, None

    fill_kwargs = dict(fill_kwargs or {})
    fill_kwargs.setdefault("color", line.get_color())
    fill_kwargs.setdefault("alpha", 0.25)
    fill_kwargs.setdefault("linewidth", 0)
    poly = ax.fill_between(fill_x, fill_y, **fill_kwargs)

    return line, poly
