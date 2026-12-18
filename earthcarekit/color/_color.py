import re
from dataclasses import dataclass
from typing import Sequence, TypeGuard

import matplotlib.colors as mcolors
import numpy as np

from ..typing import ColorLike
from ._contrast import get_best_bw_contrast_color
from ._conversion import alpha_to_hex
from ._registry import EC_COLORS


@dataclass(frozen=True)
class Color(str):
    """Represents a color with convenient conversion, blending, and alpha support.

    Extends `str` to store a color as a hex string while providing methods
    to access RGB/RGBA, set transparency, blend with other colors, and
    normalize input from various formats.

    Attributes:
        input (ColorLike): Original input used to create the color.
        name (str | None): Optional name of the color.
        is_normalized (bool): Whether the color values are normalized (0-1).
    """

    input: ColorLike
    name: str | None = None
    is_normalized: bool = False

    def __new__(
        cls,
        color_input: ColorLike,
        name: str | None = None,
        is_normalized: bool | None = None,
    ):
        """Create a Color instance from a color-like input."""
        hex_color = cls._to_hex(color_input, is_normalized=is_normalized)
        return str.__new__(cls, hex_color)

    def __init__(
        self,
        color_input: ColorLike,
        name: str | None = None,
        is_normalized: bool | None = None,
    ):
        """Initialize Color attributes."""
        object.__setattr__(self, "input", color_input)
        object.__setattr__(self, "name", name)
        if self._is_color_alpha_pair(color_input):
            _color, _ = color_input
            is_norm = Color._resolve_is_normalized(_color, is_normalized)
            object.__setattr__(self, "is_normalized", is_norm)
        elif self._is_numeric_color_sequence(color_input):
            is_norm = Color._resolve_is_normalized(color_input, is_normalized)
            object.__setattr__(self, "is_normalized", is_norm)
        else:
            object.__setattr__(self, "is_normalized", bool(is_normalized))

    def __hash__(self):
        """Return the hash of the color string."""
        return hash(str(self))

    def __eq__(self, other: object) -> bool:
        """Compare by the represented color value (hex string)."""
        if isinstance(other, Color | str):
            return str.__eq__(self, str(other))
        return NotImplemented

    def __ne__(self, other: object) -> bool:
        """Compare by the represented color value (hex string)."""
        if isinstance(other, Color | str):
            return str.__ne__(self, str(other))
        return NotImplemented

    @classmethod
    def _rgb_str_to_hex(
        cls,
        rgb_string: str,
        is_normalized: bool = False,
    ) -> str:
        """Convert an 'rgb(...)' string to a hex color."""
        if (not is_normalized and re.match(r"^rgb\(\d*,\d*,\d*\)$", rgb_string)) or (
            is_normalized and re.match(r"^rgb\(\d*\.?\d*,\d*\.?\d*,\d*\.?\d*\)$", rgb_string)
        ):
            rgb_str_list = rgb_string[4:-1].split(",")
            if is_normalized:
                rgb_tuple = tuple(float(v) for v in rgb_str_list)
            else:
                rgb_tuple = tuple(int(v) for v in rgb_str_list)
            return cls._rgb_tuple_to_hex(rgb_tuple, is_normalized=is_normalized)
        raise ValueError(f"Invalid rgb color: '{rgb_string}'")

    @classmethod
    def _rgba_str_to_hex(
        cls,
        rgba_string: str,
        is_normalized: bool = False,
    ) -> str:
        """Convert an 'rgba(...)' string to a hex color."""
        if (not is_normalized and re.match(r"^rgba\(\d*,\d*,\d*,\d*\.?\d*\)$", rgba_string)) or (
            is_normalized
            and re.match(r"^rgba\(\d*\.?\d*,\d*\.?\d*,\d*\.?\d*,\d*\.?\d*\)$", rgba_string)
        ):
            rgba_str_list = rgba_string[5:-1].split(",")
            if float(rgba_str_list[-1]) > 1:
                raise ValueError(
                    f"Invalid alpha value (must be float between 0 and 1): '{rgba_string}'"
                )
            if is_normalized:
                rgba_tuple = tuple(float(v) for v in rgba_str_list)
            else:
                rgba_tuple = tuple(
                    int(v) if i < 3 else float(v) for i, v in enumerate(rgba_str_list)
                )
            return cls._rgba_tuple_to_hex(rgba_tuple, is_normalized=is_normalized)
        raise ValueError(f"Invalid rgba color: '{rgba_string}'")

    @classmethod
    def _rgb_tuple_to_hex(
        cls,
        rgb_tuple: tuple[int | float, ...],
        is_normalized: bool = False,
    ) -> str:
        """Convert an RGB tuple to a hex color string."""
        if is_normalized:
            rgb_tuple = tuple(round(v * 255) for v in rgb_tuple)
        is_all_numeric = all(
            isinstance(v, int | float | np.integer | np.floating) for v in rgb_tuple
        )
        is_all_in_range = all(0 <= v <= 255 for v in rgb_tuple)
        if is_all_numeric and is_all_in_range:
            return "#{:02X}{:02X}{:02X}".format(*(int(round(v)) for v in rgb_tuple))
        raise ValueError(f"Invalid rgb tuple: '{rgb_tuple}'")

    @classmethod
    def _rgba_tuple_to_hex(
        cls,
        rgba_tuple: tuple[int | float, ...],
        is_normalized: bool = False,
    ) -> str:
        """Convert an RGBA tuple to a hex color string."""
        if is_normalized:
            rgba_tuple = tuple(round(v * 255) if i < 3 else v for i, v in enumerate(rgba_tuple))
        is_all_numeric = all(
            isinstance(v, int | float | np.integer | np.floating) for v in rgba_tuple
        )
        is_all_in_range = all(
            0 <= v <= 255 if i < 3 else 0 <= v <= 1 for i, v in enumerate(rgba_tuple)
        )
        if is_all_numeric and is_all_in_range:
            rgba_int_tuple = tuple(
                int(round(v)) if i < 3 else int(round(v * 255)) for i, v in enumerate(rgba_tuple)
            )
            return "#{:02X}{:02X}{:02X}{:02X}".format(*rgba_int_tuple)
        raise ValueError(f"Invalid rgba tuple: '{rgba_tuple}'")

    @classmethod
    def _hex_str_to_hex(
        cls,
        hex_string: str,
    ) -> str:
        """Normalize a hex string to standard 6- or 8-character format."""
        c = hex_string.upper()
        if re.match(r"^#[A-F0-9]{3}$", c):
            c = f"#{c[1] * 2}{c[2] * 2}{c[3] * 2}"
        elif re.match(r"^#[A-F0-9]{4}$", c):
            c = f"#{c[1] * 2}{c[2] * 2}{c[3] * 2}{c[4] * 2}"
        if not re.match(r"^#[A-F0-9]{6}$", c) and not re.match(r"^#[A-F0-9]{8}$", c):
            raise ValueError(f"Invalid hex color: '{hex_string}'")
        return c

    @staticmethod
    def _is_color_alpha_pair(color: ColorLike) -> TypeGuard[tuple[ColorLike, float]]:
        """Check whether the input is a (color, alpha) pair."""
        if isinstance(color, str) or not isinstance(color, Sequence | np.ndarray):
            return False
        if len(color) != 2:
            return False
        inner, alpha = color[0], color[1]
        return isinstance(inner, str | Sequence | np.ndarray) and isinstance(
            alpha, int | float | np.integer | np.floating
        )

    @staticmethod
    def _is_numeric_color_sequence(
        color: ColorLike,
    ) -> TypeGuard[Sequence[int | float] | np.ndarray]:
        """Check whether the input is a sequence or array of 3-4 numeric color channels."""
        if isinstance(color, str) or not isinstance(color, Sequence | np.ndarray):
            return False
        return len(color) in (3, 4)

    @staticmethod
    def _resolve_is_normalized(
        color: ColorLike,
        is_normalized: bool | None,
    ) -> bool:
        """Resolve whether sequence of color values are on the 0-1 scale (auto-detect if `None`)."""
        values = tuple(color)
        if is_normalized is None:
            return isinstance(values[0], float | np.floating)
        if is_normalized and isinstance(values[0], int | np.integer):
            raise ValueError(f"Integer color values cannot be normalized (0-1): '{values}'")
        return is_normalized

    @classmethod
    def _to_hex(cls, color: ColorLike, is_normalized: bool | None = None) -> str:
        """Convert a color input of various formats to a hex string."""
        if isinstance(color, str):
            c_str = color.strip().replace(" ", "").lower()
            if c_str == "none":
                return "#00000000"
            if c_str.startswith("#"):
                return cls._hex_str_to_hex(c_str)
            if c_str.startswith("rgb("):
                return cls._rgb_str_to_hex(c_str)
            if c_str.startswith("rgba("):
                return cls._rgba_str_to_hex(c_str)
            if c_str.startswith("rgb255("):
                return cls._rgb_str_to_hex(c_str.replace("rgb255(", "rgb("))
            if c_str.startswith("rgba255("):
                return cls._rgba_str_to_hex(c_str.replace("rgba255(", "rgba("))
            if c_str.startswith("rgb01("):
                return cls._rgb_str_to_hex(c_str.replace("rgb01(", "rgb("), is_normalized=True)
            if c_str.startswith("rgba01("):
                return cls._rgba_str_to_hex(c_str.replace("rgba01(", "rgba("), is_normalized=True)
            try:
                return EC_COLORS[c_str].upper()
            except KeyError:
                pass
            return mcolors.to_hex(c_str).upper()

        if cls._is_color_alpha_pair(color):
            _color, _alpha = color
            return cls._to_hex(_color, is_normalized)[:7] + alpha_to_hex(_alpha)

        if cls._is_numeric_color_sequence(color):
            is_norm = cls._resolve_is_normalized(color, is_normalized)
            c_tup = tuple(float(v) for v in color)
            if len(c_tup) == 3:
                return cls._rgb_tuple_to_hex(c_tup, is_norm)
            return cls._rgba_tuple_to_hex(c_tup, is_norm)

        raise TypeError(f"Invalid type for input color: '{type(color).__name__}'")

    @property
    def hex(self) -> str:
        """Returns the hex color string."""
        return str(self).upper()

    @property
    def rgb(self) -> tuple[int, int, int]:
        """Returns the RGB tuple with values in the 0-255 range."""
        hex_str = self.lstrip("#")
        return (
            int(hex_str[0:2], 16),
            int(hex_str[2:4], 16),
            int(hex_str[4:6], 16),
        )

    @property
    def alpha(self) -> float:
        """Returns the transparency alpha value in the 0-1 range."""
        if len(self) == 9:
            return int(str(self).upper()[7::], 16) / 255
        return 1.0

    @property
    def rgba(self) -> tuple[float, float, float, float]:
        """Returns the RGBA tuple with values in the 0-1 range."""
        hex_str = self.lstrip("#")
        return (
            int(hex_str[0:2], 16) / 255,
            int(hex_str[2:4], 16) / 255,
            int(hex_str[4:6], 16) / 255,
            self.alpha,
        )

    def set_alpha(self, value: float) -> "Color":
        """Returns the same color with the given transparency alpha value applied."""
        return Color(self.hex[:7] + alpha_to_hex(value), name=self.name)

    def blend(self, value: float, blend_color: ColorLike = "white") -> "Color":
        """Returns the same color blended with a second color."""
        if not 0 <= value <= 1:
            raise ValueError(f"Invalid blend value; must be in 0-1 range: '{value}'")
        c_src = self.rgb
        c_bld = Color(blend_color).rgb
        return Color(tuple(int(round((1 - value) * b + value * s)) for s, b in zip(c_src, c_bld)))

    @classmethod
    def from_optional(
        cls,
        color_input: ColorLike | None,
        alpha: float | None = None,
    ) -> "Color | None":
        """Parses optional color input and returns a `Color` instance or `None`."""
        if color_input is None:
            return None
        if color_input == "none":
            return None
        if alpha is not None:
            return cls(color_input).set_alpha(alpha)
        return cls(color_input)

    def is_close_to_white(self, threshold: float = 0.1) -> bool:
        """Check if the color is close to white."""
        rgb01 = 1 - (np.array(self.rgb) / 255)
        return bool(np.all(rgb01 < threshold))

    def get_best_bw_contrast_color(self) -> "Color":
        """
        Return black or white color depending on best contrast according to WCAG 2.0.

        See https://www.w3.org/TR/WCAG20/
        """
        return Color(get_best_bw_contrast_color(self.rgb))
