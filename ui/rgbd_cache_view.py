#!/usr/bin/python3 -I
"""View PiPER's existing RGB-D cache. Never opens USB, CAN or a control socket."""
import os
import sys
import time
import zipfile
from pathlib import Path

os.nice(10)
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
from PyQt5 import QtCore, QtGui, QtWidgets
import numpy as np
import cv2

cv2.setNumThreads(1)
CACHE = Path('/run/user') / str(os.getuid()) / 'piper-rgbd/latest.npz'
Qt = QtCore.Qt


def load_pair():
    with np.load(CACHE, allow_pickle=False) as frame:
        stamp = float(frame['timestamp_s'])
        rgb = cv2.cvtColor(frame['color'], cv2.COLOR_BGR2RGB)
        z = frame['depth']
    if not (0 <= time.time() - stamp < 2.0 and rgb.shape[:2] == z.shape):
        raise ValueError('stale or unpaired frame')
    good = np.isfinite(z) & (z > 0)
    levels = np.clip((1.5 - np.where(good, z, 1.5)) * (255 / 1.4), 0, 255).astype(np.uint8)
    depth = cv2.applyColorMap(levels, cv2.COLORMAP_JET)
    depth[~good] = 0
    return stamp, rgb, cv2.cvtColor(depth, cv2.COLOR_BGR2RGB)


class Viewer(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('PiPER  ·  RGB + Depth  |  只读预览')
        self.setStyleSheet('QWidget {background:#101720;color:#e3e9f0;font:15px sans-serif;}')
        self.resize(1160, 476)
        self.setMinimumSize(560, 260)
        self.views = []
        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(16, 14, 16, 14)
        grid.setSpacing(10)
        for column, title in enumerate(('RGB   /   腕部彩色', 'DEPTH   /   伪彩深度')):
            grid.addWidget(QtWidgets.QLabel(title), 0, column)
            label = QtWidgets.QLabel(alignment=Qt.AlignCenter)
            label.setStyleSheet('background:#080d13;')
            label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
            grid.addWidget(label, 1, column)
            grid.setColumnStretch(column, 1)
            self.views.append(label)
        self.note = QtWidgets.QLabel()
        self.note.setStyleSheet('color:#aac4d5;font-size:13px;')
        grid.addWidget(self.note, 2, 0, 1, 2)
        grid.setRowStretch(1, 1)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(250)

    def refresh(self):
        if self.isMinimized():
            return
        try:
            stamp, rgb, depth = load_pair()
        except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile, cv2.error):
            for view in self.views:
                view.clear()
            self.note.setText('等待新的相机缓存…   只读预览不会启动或重启相机')
            return
        for label, data in zip(self.views, (rgb, depth)):
            h, w = data.shape[:2]
            img = QtGui.QImage(data.data, w, h, data.strides[0], QtGui.QImage.Format_RGB888)
            label.setPixmap(QtGui.QPixmap.fromImage(img).scaled(label.size(), Qt.KeepAspectRatio, Qt.FastTransformation))
        self.note.setText('只读   ·   帧龄 %d ms     |     红近 0.10 m   →   蓝远 1.50 m     黑色为无效深度     |     Esc 关闭' %
                          ((time.time() - stamp) * 1000))

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)


if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    window = Viewer()
    window.show()
    window.refresh()
    if '--check' in sys.argv:
        print(window.note.text())
        sys.exit(int(any(label.pixmap() is None or label.pixmap().isNull() for label in window.views)))
    sys.exit(app.exec_())
