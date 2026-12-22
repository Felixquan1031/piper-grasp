"""Toolkit UI checks with synthetic sources, never camera or robot hardware."""
from pathlib import Path
import sys
import time
import tkinter as tk

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ui'))
import realsense_preview as preview


class SyntheticSource(preview.SharedCameraSource):
    def __init__(self, name, enabled):
        super().__init__(name)
        self.camera_on = enabled
        self.error = ''
        if enabled:
            self.latest = (np.full((40, 120, 3), 100, np.uint8), time.time())

    def start(self):
        pass

    def change_power(self, enabled):
        pass


@pytest.fixture
def window():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('No graphical display for toolkit tests')
    root.withdraw()
    source = preview.CameraHub({
        'realsense': SyntheticSource('RealSense D435i', True),
        'orbbec': SyntheticSource('Orbbec Gemini 305g', False),
    })
    window = preview.DepthCameraWindow(root, source)
    try:
        root.update_idletasks()
        window.tick()
        yield window
    finally:
        source.quit.set()
        source.thread.join(timeout=3)
        root.destroy()


def test_window_has_two_independent_switches_and_camera_selection(window):
    assert window.root.winfo_reqwidth() <= 720
    assert window.power_buttons['realsense']['text'] == '关闭相机'
    assert window.power_buttons['orbbec']['text'] == '开启相机'
    window.camera.set('Orbbec Gemini 305g')
    window.switch_camera()
    window.switch_mode('并排')
    assert window.source.selected == 'orbbec'
    assert window.name == 'orbbec'
    assert window.source.sources['orbbec'].mode == 'both'
    window.toggle_camera('orbbec')
    window.source.sources['orbbec'].control_thread.join(timeout=2)
    window.tick()
    assert window.power_buttons['orbbec']['text'] == '关闭相机'
    assert window.source.sources['realsense'].camera_on is True


def test_orbbec_shutdown_requires_confirmation(window, monkeypatch):
    source = window.source.sources['orbbec']
    source.camera_on = True
    monkeypatch.setattr(preview.messagebox, 'askyesno', lambda *_args, **_kwargs: False)
    window.toggle_camera('orbbec')
    assert source.camera_on is True
    assert source.control_thread is None
    monkeypatch.setattr(preview.messagebox, 'askyesno', lambda *_args, **_kwargs: True)
    window.toggle_camera('orbbec')
    source.control_thread.join(timeout=2)
    window.tick()
    assert source.camera_on is False
    assert window.power_buttons['orbbec']['text'] == '开启相机'
    assert window.source.sources['realsense'].camera_on is True
