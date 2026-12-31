# -*- coding: utf-8 -*-

"""Original, PCA-based Active Appearance Model (AAM) (bug-fixed version)."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from aam_base import AamModelBase


class AamModel(AamModelBase):
    """The PCA-based AAM model (independent shape and shape-free texture PCA)."""

    def __init__(self, n_components_shape=None, n_components_texture=None):
        super().__init__()
        self.pca_shape = PCA(whiten=False, n_components=n_components_shape)
        self.pca_texture = PCA(whiten=False, n_components=n_components_texture)

    def _buildShapeModel(self):
        """Perform Principal Component Analysis on Procrustes-aligned shape data."""
        print(f'... performing PCA shape analysis on {len(self)} shapes')
        shape_data = self._retrieveShapeDataVector()
        self.pca_shape.fit(shape_data)
        print(f'AAM PCA shape model: found {self.getNumShapeParams()} components')

    def _buildTextureModel(self):
        """Perform Principal Component Analysis on mean-shape-warped texture data."""
        print(f'... performing PCA texture analysis on {len(self)} textures')
        texture_data = self._retrieveTextureDataVector()
        self.pca_texture.fit(texture_data)
        print(f'AAM PCA texture model: found {self.getNumTextureParams()} components')

    def getNumShapeParams(self):
        return self.pca_shape.components_.shape[0]

    def shapeDataVecToParams(self, shape_data):
        return self.pca_shape.transform(shape_data.reshape(1, -1)).flatten()

    def shapeParamsToShape(self, p_params, dst):
        """Back-project shape parameters p_i to 2D landmark coordinates."""
        dst[:] = self.pca_shape.inverse_transform(np.reshape(p_params, (1, -1))).reshape(-1, 2)

    def getNumTextureParams(self):
        return self.pca_texture.components_.shape[0]

    def textureDataVecToParams(self, texture_data):
        return self.pca_texture.transform(texture_data.reshape(1, -1)).flatten()

    def textureParamsToTexture(self, lambd_params, dst):
        """Back-project texture parameters lambda_i to mean-shape texture."""
        if dst is None:
            dst = np.zeros(self.a0_mask.shape)
        dst[self.a0_mask] = self.pca_texture.inverse_transform(np.reshape(lambd_params, (1, -1))).reshape(-1,)
        return dst

    def getMeanShape(self, map_to_a0=False):
        if map_to_a0:
            return self.pca_shape.mean_.reshape(-1, 2) + self.a0_offset
        else:
            return self.pca_shape.mean_.reshape(-1, 2)

    def getShapeComponent(self, idx):
        return self.pca_shape.components_[idx].reshape(-1, 2)

    def pcaShapeGetS(self, idx, map_to_a0=False):
        """Return s_i shape PCA component (idx=0 is mean shape)."""
        if idx == 0:
            if not map_to_a0:
                return self.pca_shape.mean_.reshape(-1, 2)
            else:
                return self.pca_shape.mean_.reshape(-1, 2) + self.a0_offset
        else:
            return self.pca_shape.components_[idx - 1].reshape(-1, 2)

    def getMeanTexture(self, dst=None):
        return self.pcaTextureGetA(0, dst=dst)

    def getTextureComponent(self, idx, dst=None):
        return self.pcaTextureGetA(idx + 1, dst=dst)

    def pcaTextureGetA(self, idx, dst=None):
        if dst is None:
            dst = np.ma.masked_array(np.zeros(self.a0_mask.shape), mask=~self.a0_mask)
        else:
            assert dst.shape == self.a0_mask.shape, 'Texture size mismatch'
        if idx == 0:
            dst[self.a0_mask] = self.pca_texture.mean_
        else:
            dst[self.a0_mask] = self.pca_texture.components_[idx - 1]
        return dst

    def displayShapeModel(self):
        """Show mean shape and first 5 shape PCA components."""
        s0_normalized = self.getMeanShape().copy()
        s0_normalized[:, 0] /= 2.0 * np.max(np.abs(s0_normalized[:, 0]))
        s0_normalized[:, 1] /= 2.0 * np.max(np.abs(s0_normalized[:, 1]))

        nrows, ncols = 2, 3
        fig, ax = plt.subplots(nrows=nrows, ncols=ncols, sharex=True, sharey=True)
        ax[0][0].plot(s0_normalized[:, 0], s0_normalized[:, 1], 'ko', markersize=2)
        ax[0][0].set_title('Mean shape')
        ax[0][0].axis([-.65, .65, .65, -.65])
        for idx in range(min(self.getNumShapeParams(), nrows * ncols - 1)):
            i = (idx + 1) // ncols
            j = (idx + 1) % ncols
            ax[i][j].plot(s0_normalized[:, 0], s0_normalized[:, 1], 'k.', markersize=2)
            shape_component = self.getShapeComponent(idx)
            ax[i][j].quiver(
                s0_normalized[:, 0], s0_normalized[:, 1],
                shape_component[:, 0], shape_component[:, 1],
                color='r', units='xy', pivot='mid', width=5e-3, scale=2
            )
            ax[i][j].set_title(f'Component {idx}')
            ax[i][j].axis([-.65, .65, .65, -.65])
        return fig

    def displayTextureModel(self):
        """Show mean texture and first 5 texture PCA components."""
        nrows, ncols = 2, 3
        fig, ax = plt.subplots(nrows=nrows, ncols=ncols, sharex=True, sharey=True)
        ax[0][0].imshow(self.getMeanTexture(), cmap='gray')
        ax[0][0].set_title('Mean texture')
        for idx in range(min(self.getNumTextureParams(), nrows * ncols - 1)):
            img = self.getTextureComponent(idx)
            i = (idx + 1) // ncols
            j = (idx + 1) % ncols
            ax[i][j].imshow(img, cmap='gray')
            ax[i][j].set_title(f'Texture component {idx}')
        return fig
