def _validate_alpha(value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"Invalid alpha value; must be in 0-1 range: '{value}'")


def alpha_to_hex(value: float) -> str:
    """Converts transparency alpha value between 0 and 1 to 2 digit hex value."""
    _validate_alpha(value)
    return "{:02X}".format(int(round(value * 255)))
