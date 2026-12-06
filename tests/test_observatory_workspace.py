"""Desktop workspace behavior with no receiver or mount connected."""

from types import SimpleNamespace
import tkinter as tk

import numpy as np
from PIL import Image
import pytest

import kstars_workspace
from rtl_realtime_gui import MultiSourceApp
import sky_projection as sp
from dss_sky_chart import project_texture
import theme


def test_dss_uses_the_same_rays_as_the_catalog_and_rejects_ground():
    # Color encodes the texture's RA column and Dec row.
    tex = np.zeros((180, 360, 3), dtype=np.uint8)
    tex[:, :, 0] = np.arange(360) % 251
    tex[:, :, 1] = np.arange(180)[:, None]
    camera = sp.camera_matrix(180, 90)
    horizon = sp.horizon_matrix(25.3183, 116.8)
    view = (100.5, 100.5, 82., 201., 201.)
    pixels = np.asarray(project_texture(tex, view, camera, horizon))
    for x, y in ((100, 100), (100, 160), (157, 104), (49, 101), (93, 44)):
        ray = camera.T @ sp.screen_to_camera(x + .5, y + .5, *view[:3])
        ra, dec = sp.vec_to_radec(horizon.T @ ray)
        assert tuple(pixels[y, x]) == (int(ra) % 251, int(90 - dec), 0)
    assert tuple(pixels[20, 20]) == (8, 12, 18)


def test_workspace_owns_windows_and_has_a_fixed_stop_button(tmp_path, monkeypatch):
    monkeypatch.setenv("RTL_SDR_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(kstars_workspace, "bundle_root", lambda: tmp_path)
    Image.new("RGB", (4096, 2048), (25, 29, 34)).save(tmp_path / "DSS2_J2000.jpg")
    try:
        root = MultiSourceApp(observatory=True)
    except tk.TclError as exc:
        if "display" not in str(exc):
            raise
        pytest.skip(f"no display: {exc}")
    closed = False
    try:
        sky = root.observatory
        sky.geometry(f"{theme.px(1000)}x{theme.px(450)}+0+0")
        root.update()
        chart = sky.chart
        assert chart.all_sky and chart._photo is not None
        assert not root.windows and sky.ptz is None

        stop_y = sky.stop_btn.winfo_rooty()
        for page in sky._workspace_tabs.tabs():
            sky._workspace_tabs.select(page)
            root.update()
            assert sky.stop_btn.winfo_viewable()
            assert sky.stop_btn.winfo_rooty() == stop_y
            assert stop_y + sky.stop_btn.winfo_height() <= sky.winfo_rooty() + sky.winfo_height()

        bounds, i = chart._constellation_hits[0]
        x0, y0, x1, y1 = bounds
        click = (round((x0 + x1) / 2), round((y0 + y1) / 2))
        chart._select_at(*click)
        assert sky._selected["kind"] == "constellation"
        assert sky._selected["name"] == chart.cat.con_name[i]
        assert chart.pick(0, 0) is None
        chart._on_wheel(SimpleNamespace(x=click[0], y=click[1], delta=120))
        assert not chart.all_sky and chart.fov < 180
        chart.reset_view()
        assert chart.all_sky

        sky.spectrum_btn.invoke()
        root.update()
        source = root.windows[0]
        assert source is sky.spectrum and not source.running
        source.gain_var.set("24")
        source._on_close()
        root.update()
        assert sky.winfo_exists() and sky.spectrum is None and not root.windows
        sky.spectrum_btn.invoke()
        root.update()
        assert root.windows[0].gain_var.get() == "24"
        root._close_observatory()
        root.update()
        closed = True
        assert not root.windows
    finally:
        if not closed:
            root._close_observatory()
            root.update()
