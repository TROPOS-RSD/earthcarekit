import matplotlib.colors as mcolors

from ._registry import EC_COLORS


def register_ec_colors() -> None:
    """Registers all `ec:` colors with matplotlib.

    The function is called automatically on importing `earthcarekit.color`.

    Examples:
        >>> import matplotlib.colors as mcolors
        >>> import earthcarekit as eck
        >>> eck.color.register_ec_colors()
        >>> mcolors.to_hex("ec:red")
        '#ff1f5b'
    """
    mapping = mcolors.get_named_colors_mapping()
    for name, hex_color in EC_COLORS.items():
        mapping[name] = hex_color
