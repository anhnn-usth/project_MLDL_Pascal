# -*- coding: utf-8 -*-

"""Shape list (bug-fixed version of lecturer's shape_list.py)."""

import argparse
import glob
import os
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import scipy.spatial

from procrustes import ComputeProcrustesAnalysis
from shape import Shape


class ShapeList(list):
    """A list of Shape objects with database browsing and Procrustes alignment methods."""

    verbose = False

    def __init__(self):
        super().__init__()
        self.filename = None
        self.img_shape = None
        self.mean_shape = None
        self.mean_shape_centered = None
        self._datadir = None

    def setDataDir(self, datadir):
        self._datadir = datadir

    def save(self, filename=None, compress=3):
        """Save instance to file."""
        # BUG FIX: resolve default filename BEFORE calling os.path.abspath(filename)
        if filename is None:
            filename = self.filename
        else:
            self.filename = filename
        assert filename is not None, 'No filename specified for saving'
        print(f'... saving {os.path.abspath(filename)}')
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        joblib.dump(self, filename, compress=compress)

    @classmethod
    def load(cls, filename):
        """Load instance from file."""
        print(f'... loading {os.path.abspath(filename)}')
        obj = joblib.load(filename)
        # BUG FIX: was `assert not isinstance(obj, cls.__class__)`, which checks `isinstance(obj, type)`!
        assert isinstance(obj, cls), (
            f'{obj.__class__.__name__} object is not an instance of {cls.__name__}'
        )
        print(f'... found {len(obj)} shapes')
        obj.filename = os.path.abspath(filename)
        return obj

    def loadImg(self, idx):
        img_path = list.__getitem__(self, idx).img_path
        if not os.path.exists(img_path):
            assert self._datadir is not None, f'Image {img_path} not found and datadir is not set'
            img_path = os.path.join(self._datadir, os.path.basename(img_path))
            list.__getitem__(self, idx).img_path = img_path
        return list.__getitem__(self, idx).loadImg()

    def getPoints(self, idx):
        return list.__getitem__(self, idx).points

    def getAlignedPoints(self, idx, dst_shape):
        return list.__getitem__(self, idx).getAlignedPoints(dst_shape=dst_shape)

    def getNumPoints(self):
        return self.mean_shape.shape[0]

    def computeGlobalProcrustesAnalysis(self):
        """Perform Generalized Procrustes Analysis (GPA) on shapes."""
        print(f'... performing global procrustes analysis on {len(self)} shapes')
        shapes = np.array([shape.points for shape in self], dtype=float)
        # BUG FIX: copy reference_shape so in-place update of shapes[0] does not mutate it
        reference_shape = shapes[0].copy()
        num_iter_max = 10
        k = 0
        while k < num_iter_max:
            for idx, shape in enumerate(shapes):
                aligned, _ = ComputeProcrustesAnalysis(reference_shape, shape)
                shapes[idx] = aligned
            self.mean_shape = np.mean(shapes, axis=0)
            if np.max(np.abs(self.mean_shape - reference_shape)) < 1.0:
                break
            reference_shape = self.mean_shape.copy()
            k += 1

        self.mean_shape_centered = np.copy(self.mean_shape)
        self.mean_shape_centered[:, 0] -= np.mean(self.mean_shape_centered[:, 0])
        self.mean_shape_centered[:, 1] -= np.mean(self.mean_shape_centered[:, 1])

    @classmethod
    def createTextureMask(cls, points_xy):
        assert np.min(points_xy) >= 0.0, 'Only positive coordinates are allowed'
        tesselation = scipy.spatial.Delaunay(points_xy)
        width = int(np.ceil(np.max(points_xy[:, 0])))
        height = int(np.ceil(np.max(points_xy[:, 1])))
        grid = np.mgrid[0:width + 1, 0:height + 1]
        return tesselation.find_simplex(grid.T) != -1

    def display(self, aligned=False):
        plt.figure()
        for shape in self:
            if aligned:
                points, _ = shape.getAlignedPoints(self.mean_shape)
            else:
                points = shape.points
            plt.plot(points[:, 0], points[:, 1], 'kx', linewidth=0.5)
        if aligned:
            plt.plot(self.mean_shape[:, 0], self.mean_shape[:, 1], 'ro', linewidth=2, label='Mean shape')
            plt.legend()
            plt.title('Shapes (aligned)')
        else:
            plt.title('Shapes (unaligned)')
        plt.axis('scaled')
        plt.gca().invert_yaxis()

    def loadDirCohnKanade(self, input_dir, num_shapes=None, seed=None):
        print('... reading Cohn-Kanade database')
        self.setDataDir(input_dir)
        self.clear()

        search_pattern = os.path.join(
            input_dir, 'S[0-9][0-9][0-9]_[0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_landmarks.txt'
        )
        # BUG FIX: sort files for deterministic ordering across filesystems
        files = sorted(glob.glob(search_pattern))
        assert len(files) > 0, 'No file found in input directory'
        if num_shapes is not None:
            # BUG FIX: sample without replacement (original used np.random.randint -> duplicates)
            rng = np.random.default_rng(seed)
            n_pick = min(num_shapes, len(files))
            indices = np.sort(rng.choice(len(files), size=n_pick, replace=False))
            files = [files[i] for i in indices]

        n_landmarks = None
        for file in files:
            shape = Shape.loadCohnKanade(file)
            if n_landmarks is None:
                n_landmarks = shape.getNumPoints()
            else:
                assert n_landmarks == shape.getNumPoints(), 'Mismatch in number of landmarks'
            self.append(shape)

        print(f'... found {len(self)} shapes')
        self.computeGlobalProcrustesAnalysis()


def main(argv):
    plt.close('all')

    parser = argparse.ArgumentParser(
        description='Test: read, process and display N randomly selected and aligned shapes from the '
                    'Cohn-Kanade re-organized dataset'
    )
    parser.add_argument('input_dir', help='input directory')
    parser.add_argument(
        '-N', '--num_shapes', type=int, default=None,
        help='number of shapes to read and process (leave empty to use all shapes)'
    )

    if len(argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args(argv[1:])
    input_dir = os.path.abspath(args.input_dir)
    num_shapes = args.num_shapes

    print('*** Testing shape list analyzer reader ***')
    print(f'... input_dir: "{input_dir}"')
    print(f'... num_shapes: {"ALL" if num_shapes is None else num_shapes}')

    shape_list = ShapeList()
    shape_list.loadDirCohnKanade(input_dir=input_dir, num_shapes=num_shapes)
    shape_list.display(aligned=False)
    shape_list.display(aligned=True)
    plt.show()


if __name__ == '__main__':
    main(sys.argv)
