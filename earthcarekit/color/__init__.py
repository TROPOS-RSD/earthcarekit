"""
**earthcarekit.color**

Color utilities.

## Notes

This module depends on other internal modules:

- [earthcarekit.typing][]

---
"""

from ..typing import ColorLike
from ._color import Color
from ._conversion import alpha_to_hex
from ._registry import EC_COLORS

__all__ = [
    "alpha_to_hex",
    "Color",
    "ColorLike",
    "EC_COLORS",
]
