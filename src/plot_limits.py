"""Pure axis-limit arithmetic for zoom, pan and live autoscaling."""

from __future__ import annotations

import numpy as np


def stable_limits(
    current: tuple[float, float] | None,
    data_low: float,
    data_high: float,
    *,
    pad_fraction: float = 0.12,
    min_pad: float = 1.0,
    shrink_ratio: float = 2.5,
) -> tuple[float, float]:
    """Autoscale limits for live data without changing them every frame.

    Returns ``current`` unchanged while the data still fits and fills a
    reasonable part of it.  Otherwise returns padded limits around the data.
    The padding gives headroom, so ordinary frame-to-frame noise does not
    move the axis (each move forces a full Matplotlib redraw).
    """
    low, high = sorted((float(data_low), float(data_high)))
    span = max(high - low, 1e-3)
    pad = max(float(min_pad), span * float(pad_fraction))
    if current is not None:
        cur_low, cur_high = sorted((float(current[0]), float(current[1])))
        fits = cur_low <= low and high <= cur_high
        not_too_loose = (cur_high - cur_low) <= shrink_ratio * (span + 2.0 * pad)
        if fits and not_too_loose:
            return (float(current[0]), float(current[1]))
    return (low - pad, high + pad)


def mid(limits: tuple[float, float]) -> float:
    return (limits[0] + limits[1]) / 2.0


def event_has_ctrl(event) -> bool:
    if event.key and "control" in str(event.key).lower():
        return True
    gui_event = getattr(event, "guiEvent", None)
    return bool(gui_event is not None and getattr(gui_event, "state", 0) & 0x0004)

def is_right_click(event) -> bool:
    button = getattr(event, "button", None)
    return button == 3 or "right" in str(button).lower()

def is_left_click(event) -> bool:
    button = getattr(event, "button", None)
    return button == 1 or "left" in str(button).lower()

def shift_limits(
    limits: tuple[float, float],
    delta: float,
    bounds: tuple[float, float] | None = None,
) -> tuple[float, float]:
    lo, hi = sorted((float(limits[0]), float(limits[1])))
    span = hi - lo
    new_lo = lo + delta
    new_hi = hi + delta
    if bounds is not None:
        b_lo, b_hi = sorted((float(bounds[0]), float(bounds[1])))
        if span >= b_hi - b_lo:
            return (b_lo, b_hi)
        if new_lo < b_lo:
            new_hi += b_lo - new_lo
            new_lo = b_lo
        if new_hi > b_hi:
            new_lo -= new_hi - b_hi
            new_hi = b_hi
    return (new_lo, new_hi)

def zoom_limits(
    limits: tuple[float, float],
    anchor: float,
    factor: float,
    min_span: float,
    bounds: tuple[float, float] | None = None,
) -> tuple[float, float]:
    lo, hi = sorted((float(limits[0]), float(limits[1])))
    if not np.isfinite(anchor):
        anchor = (lo + hi) / 2.0

    span = max((hi - lo) * factor, min_span)
    if bounds is not None:
        b_lo, b_hi = sorted((float(bounds[0]), float(bounds[1])))
        full_span = b_hi - b_lo
        if span >= full_span:
            return (b_lo, b_hi)
        anchor = min(max(anchor, b_lo), b_hi)

    ratio = 0.5 if hi == lo else (anchor - lo) / (hi - lo)
    ratio = min(max(ratio, 0.0), 1.0)
    new_lo = anchor - span * ratio
    new_hi = new_lo + span

    if bounds is not None:
        b_lo, b_hi = sorted((float(bounds[0]), float(bounds[1])))
        if new_lo < b_lo:
            new_hi += b_lo - new_lo
            new_lo = b_lo
        if new_hi > b_hi:
            new_lo -= new_hi - b_hi
            new_hi = b_hi
        new_lo = max(new_lo, b_lo)
        new_hi = min(new_hi, b_hi)

    return (new_lo, new_hi)
