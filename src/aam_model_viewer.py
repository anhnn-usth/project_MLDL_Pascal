#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Active Appearance Model (AAM) interactive viewer based on PyQt6 (bug-fixed)."""

import argparse
import itertools
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from PyQt6 import QtCore, QtGui
from PyQt6.QtCore import Qt, pyqtSlot
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

# BUG FIX: import AamModel at module top-level so type checks work when imported externally
from aam_pca import AamModel

# BUG FIX: scale slider steps by 100 so small-variance components (< 0.5) retain fine control
SLIDER_SCALE = 100


class AamModelCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None, width=4, height=6, dpi=100):
        self._fig = Figure(figsize=(width, height), dpi=dpi, facecolor='black', tight_layout=True)
        self._fig.patch.set_alpha(0.0)

        super().__init__(self._fig)
        self.setParent(parent)

        FigureCanvasQTAgg.setSizePolicy(self, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        FigureCanvasQTAgg.updateGeometry(self)

        self._ax = self._fig.add_subplot(111)
        self._ax.set_title('AAM Model')

    def displayImg(self, img):
        self._ax.cla()
        self._ax.imshow(img, cmap='gray')
        self.draw()


class AamModelViewer(QDialog):
    def __init__(self, model=None):
        assert model is not None, 'An AAM model is needed'
        super().__init__()

        self.initRenderingData(model)
        self.resize(250, 150)
        self.move(300, 300)
        self.setWindowTitle('AAM model viewer')

        self._canvas = AamModelCanvas(self, width=4, height=6)

        windowLayout = QHBoxLayout()
        windowLayout.addWidget(self._canvas)

        param_layout = QVBoxLayout()
        reset_btn = QPushButton('Reset')
        reset_btn.clicked.connect(self.on_reset)
        param_layout.addWidget(reset_btn)

        groupbox = QGroupBox('Shape Parameters')
        layout = QVBoxLayout()
        self._shape_sliders = [QSlider(Qt.Orientation.Horizontal) for _ in range(self._n_shape_params)]
        for slider in self._shape_sliders:
            slider.valueChanged.connect(self.onShapeParamUpdate)
            layout.addWidget(slider)
        groupbox.setLayout(layout)
        param_layout.addWidget(groupbox)

        groupbox = QGroupBox('Texture Parameters')
        layout = QVBoxLayout()
        self._texture_sliders = [QSlider(Qt.Orientation.Horizontal) for _ in range(self._n_texture_params)]
        for slider in self._texture_sliders:
            slider.valueChanged.connect(self.onTextureParamUpdate)
            layout.addWidget(slider)
        groupbox.setLayout(layout)
        param_layout.addWidget(groupbox)

        windowLayout.addLayout(param_layout)
        self.setLayout(windowLayout)

        self.initSliderRanges()
        self.setGeometry(50, 50, 480, 640)
        self.show()

        self.updateShapeParams()
        self.updateTextureParams()
        self.updateModel()

    def initSliderRanges(self):
        for k, slider in enumerate(self._shape_sliders):
            valrange = self._model.pca_shape.explained_variance_[k] if isinstance(self._model, AamModel) else 1.0
            scaled = max(1, int(round(3.0 * np.sqrt(valrange) * SLIDER_SCALE)))
            slider.setMinimum(-scaled)
            slider.setMaximum(scaled)
        for k, slider in enumerate(self._texture_sliders):
            valrange = self._model.pca_texture.explained_variance_[k] if isinstance(self._model, AamModel) else 1.0
            scaled = max(1, int(round(3.0 * np.sqrt(valrange) * SLIDER_SCALE)))
            slider.setMinimum(-scaled)
            slider.setMaximum(scaled)

    def initRenderingData(self, model):
        self._model = model
        self._n_shape_params = min(model.getNumShapeParams(), 10)
        self._n_texture_params = min(model.getNumTextureParams(), 10)
        self._shape_params = np.zeros(model.getNumShapeParams())
        self._texture_params = np.zeros(self._model.getNumTextureParams())
        _, self._shape_rec, self._texture_rec = self._model.render(self._shape_params, self._texture_params)

    def updateModel(self):
        img_rec, self._shape_rec, self._texture_rec = self._model.render(
            self._shape_params, self._texture_params,
            texture_rec=self._texture_rec, shape_rec=self._shape_rec
        )
        self._canvas.displayImg(img_rec)

    def updateShapeParams(self):
        self._shape_params[:] = 0.0
        self._shape_params[:self._n_shape_params] = np.array(
            [slider.value() / SLIDER_SCALE for slider in self._shape_sliders]
        )

    def updateTextureParams(self):
        self._texture_params[:] = 0.0
        self._texture_params[:self._n_texture_params] = np.array(
            [slider.value() / SLIDER_SCALE for slider in self._texture_sliders]
        )

    @pyqtSlot()
    def on_reset(self):
        try:
            # BUG FIX: PyQt6 uses Qt.CursorShape.WaitCursor instead of Qt.WaitCursor
            QApplication.setOverrideCursor(QtGui.QCursor(Qt.CursorShape.WaitCursor))
            for slider in itertools.chain(self._shape_sliders, self._texture_sliders):
                slider.blockSignals(True)
                slider.setValue(0)
                slider.blockSignals(False)
            self.updateShapeParams()
            self.updateTextureParams()
            self.updateModel()
            QApplication.restoreOverrideCursor()
        except Exception:
            QApplication.restoreOverrideCursor()
            sys.stderr.write(f'Unexpected error: {sys.exc_info()}\n')

    @pyqtSlot()
    def onShapeParamUpdate(self):
        try:
            self.updateShapeParams()
            self.updateModel()
        except Exception:
            sys.stderr.write(f'Unexpected error: {sys.exc_info()}\n')

    @pyqtSlot()
    def onTextureParamUpdate(self):
        try:
            self.updateTextureParams()
            self.updateModel()
        except Exception:
            sys.stderr.write(f'Unexpected error: {sys.exc_info()}\n')


if __name__ == '__main__':
    plt.close('all')

    parser = argparse.ArgumentParser(description='AAM model viewer')
    parser.add_argument('input_model', help='input AAM model file')

    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args()
    input_model = os.path.abspath(args.input_model)

    print('*** Viewing AAM model ***')
    print(f'... input_model: "{input_model}"')

    model = AamModel.load(input_model)

    app = QtCore.QCoreApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    window = AamModelViewer(model)
    window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    window.show()
    app.exec()
