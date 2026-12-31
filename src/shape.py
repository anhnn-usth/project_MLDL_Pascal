# -*- coding: utf-8 -*-

"""(2D) shape / fiducial points (bug-fixed version of lecturer's shape.py)."""

import argparse
import collections
import glob
import os
import re
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import skimage.transform

from procrustes import ComputeProcrustesAnalysis

Rect = collections.namedtuple('Rect', 'x_min x_max y_min y_max')


class Shape(object):
    """
    Fiducial points for image annotations.

    Note: (x, y) positions follow top-left origin image convention:
    each (x, y) point maps to pixel Image[y, x].
    """

    _cohn_kanade_emotion_dict = {
        None: '???',
        0: 'Neutral',
        1: 'Anger',
        2: '???',       # Contempt in CK+ (18 samples); excluded in 7-class benchmark
        3: 'Disgust',
        4: 'Fear',
        5: 'Happiness',
        6: 'Sadness',
        7: 'Surprise',
    }
    _emotion_labels = ['Neutral', 'Anger', 'Disgust', 'Fear', 'Happiness', 'Sadness', 'Surprise']

    def __init__(self, points=None):
        self.name = None
        self.subject_id = None
        self.session_id = None
        self.frame_id = None
        self.emotion_label = None
        self.raw_emotion_code = None
        self.facs = []

        self.points = points
        # BUG FIX: was `self.img_shape = tuple` (the type object instead of None)
        self.img_shape = None
        self.img_path = ''
        self.points_filename = None
        self.emotion_filename = None
        self.facs_filename = None

    def getNumPoints(self):
        return self.points.shape[0]

    def loadImg(self):
        """Load image file linked to shape instance as float64 in [0, 1]."""
        img = cv2.imread(self.img_path, flags=cv2.IMREAD_GRAYSCALE)
        assert img is not None, f'Failed to read image {self.img_path}'
        self.img_shape = img.shape
        return img.astype(float) / 255.0

    def display(self, background_img=None, fig=None, pointcolor='r.', textcolor='red', title=None):
        if fig is None:
            fig = plt.figure()
            if background_img is None:
                fig.gca().invert_yaxis()
        ax = fig.gca()
        if background_img is not None:
            ax.imshow(background_img, cmap='gray')
        ax.plot(self.points[:, 0], self.points[:, 1], pointcolor)
        if textcolor is not None:
            for idx, point in enumerate(self.points):
                ax.text(point[0], point[1], str(idx), color=textcolor)
        # BUG FIX: matplotlib Figure has no set_title(); set title on Axes
        if title is not None:
            ax.set_title(title)
        return fig

    def getAlignedPoints(self, dst_shape):
        """Return aligned points and similarity (Procrustes) transform to dst_shape."""
        return ComputeProcrustesAnalysis(dst_shape, self.points)

    @classmethod
    def warpImage(cls, img, tform, output_shape=None):
        warped_img = skimage.transform.warp(img, tform, output_shape=output_shape)
        if img.dtype == np.uint8:
            print('warning: perf pitfall : using skimage warp on uint8 image...')
            return np.round(255 * warped_img).astype(np.uint8)
        else:
            return warped_img

    @classmethod
    def loadCohnKanade(cls, path):
        """Load data from Cohn-Kanade *_landmarks.txt annotation file."""
        basename = os.path.basename(path)
        r = re.compile(r'S(\d+)_(\d+)_(\d+)_landmarks.txt')
        res = r.findall(basename)
        assert len(res) == 1, 'File does not match Cohn-Kanade pattern'
        # BUG FIX: preserve frame_id instead of discarding it
        subject_id, session_id, frame_id = res[0]

        assert os.path.exists(path), f'Landmarks file {path} does not exist'
        img_path = path.replace('_landmarks.txt', '.png')
        assert os.path.exists(img_path), f'Image file {img_path} does not exist'
        emotion_path = path.replace('_landmarks.txt', '_emotion.txt')
        assert os.path.exists(emotion_path), f'Emotion label file {emotion_path} does not exist'

        shape = cls()
        shape.subject_id = int(subject_id)
        shape.session_id = int(session_id)
        shape.frame_id = int(frame_id)
        shape.name = basename.replace('_landmarks.txt', '')
        shape.img_path = img_path
        shape.points_filename = path
        shape.emotion_filename = emotion_path

        with open(path, 'r') as f:
            shape.points = np.array([[float(x) for x in line.split()] for line in f if line.strip()])
        assert shape.points.shape[0] != 0, f'No landmark found in file {path}'

        with open(emotion_path, 'r') as f:
            code = int(round(float(f.readline())))
            shape.raw_emotion_code = code
            shape.emotion_label = shape._cohn_kanade_emotion_dict.get(code, '???')

        return shape


def main(argv):
    plt.close('all')

    parser = argparse.ArgumentParser(
        description='Test: read and display a random shape from the Cohn-Kanade re-organized dataset'
    )
    parser.add_argument('input_dir', help='input directory')

    if len(argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args(argv[1:])
    input_dir = os.path.abspath(args.input_dir)

    print('*** Testing shape reader ***')
    print(f'... input_dir: {input_dir}')

    search_pattern = os.path.join(
        input_dir, 'S[0-9][0-9][0-9]_[0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_landmarks.txt'
    )
    files = sorted(glob.glob(search_pattern))
    assert len(files) > 0, 'No file found in input directory'
    landmark_path = files[np.random.randint(0, len(files))]
    shape = Shape.loadCohnKanade(landmark_path)
    img = shape.loadImg()

    shape.display(background_img=img, title=f'{shape.name} ({shape.emotion_label})')
    print('*********** DONE! **********')
    plt.show()


if __name__ == '__main__':
    main(sys.argv)
