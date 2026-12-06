"""Partial redraw (blitting) for a Matplotlib canvas embedded in Tk.

Static content (axes, grid, tick labels) is rendered by a normal full draw
and cached per axes; each refresh restores that cache and redraws only the
live artists.  The live artists are marked animated, so a full draw leaves
them out of the cache (no stale copy of the previous trace) and the
``draw_event`` hook paints them back on top.  Any full draw, whether from a
resize, a zoom handler's ``draw_idle()`` or ``invalidate()``, therefore
refreshes the cache automatically.
"""

from __future__ import annotations

from collections.abc import Iterable


class BlitManager:
    def __init__(self, canvas, artists_by_axes: dict) -> None:
        self.canvas = canvas
        self.artists_by_axes = {ax: tuple(artists) for ax, artists in artists_by_axes.items()}
        self._backgrounds: dict = {}
        self._size: tuple[int, int] | None = None
        self.full_draws = 0
        for artists in self.artists_by_axes.values():
            for artist in artists:
                artist.set_animated(True)
        canvas.mpl_connect("draw_event", self._on_draw)

    def invalidate(self, _event=None) -> None:
        """Mark the cache stale; the next update() performs one full draw."""
        self._backgrounds.clear()
        self._size = None

    @property
    def ready(self) -> bool:
        # A full draw has happened at this size; hidden axes have no cache.
        return self._size is not None and self._size == self._canvas_size()

    def _canvas_size(self) -> tuple[int, int]:
        return tuple(int(v) for v in self.canvas.get_width_height(physical=True))

    def _on_draw(self, event) -> None:
        if event is not None and event.canvas is not self.canvas:
            return
        self.full_draws += 1
        # Hidden axes (the optional IQ plot) cost nothing: no cache, no draws.
        shown = {ax: artists for ax, artists in self.artists_by_axes.items() if ax.get_visible()}
        self._backgrounds = {ax: self.canvas.copy_from_bbox(ax.bbox) for ax in shown}
        self._size = self._canvas_size()
        # Paint the live artists into the buffer the backend is about to show.
        for ax, artists in shown.items():
            for artist in artists:
                if artist.get_visible():
                    ax.draw_artist(artist)

    def update(self, dirty_axes: Iterable | None = None) -> None:
        """Redraw the live artists of ``dirty_axes`` (all axes by default)."""
        if not self.ready:
            self.canvas.draw()
            return
        axes_list = list(self.artists_by_axes) if dirty_axes is None else list(dirty_axes)
        for ax in axes_list:
            background = self._backgrounds.get(ax)
            if background is None:
                continue
            self.canvas.restore_region(background)
            for artist in self.artists_by_axes[ax]:
                if artist.get_visible():
                    ax.draw_artist(artist)
            self.canvas.blit(ax.bbox)
