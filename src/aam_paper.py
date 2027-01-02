"""Active Appearance Model as written in the paper of Cootes, Edwards and Taylor (1998).

The lecturer's AAM (aam_pca.py) stops after two separate PCAs. This one also has the grey-level normalisation,
the combined PCA and the search of the paper. Section and equation numbers are those of the paper.

    python src/aam_paper.py data_folder/cohn-kanade-organised       (shows the search on people it has never seen)
"""

import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import ConvexHull, Delaunay
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from shape_list import ShapeList

NUM_LEVELS = 3              # 10000, 2500 and about 600 pixels (section 3.2)
NUM_PIXELS = 10000
VARIANCE = 0.98             # section 2.2
NUM_DISPLACEMENTS = 5       # random displacements of each training face (section 3.2)
RIDGE = 10000               # strength of the ridge regression
LEFT_EYE, RIGHT_EYE = slice(36, 42), slice(42, 48)      # landmarks around the eyes


def fit_pose(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Pose (sx, sy, tx, ty) that best moves the points src onto dst: scale, rotation and translation."""
    x, y = src.T
    one, zero = np.ones_like(x), np.zeros_like(x)
    equations = np.concatenate([np.stack([x, -y, one, zero], axis=1), np.stack([y, x, zero, one], axis=1)])
    return np.linalg.lstsq(equations, dst.T.ravel(), rcond=None)[0]


def apply_pose(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    sx, sy, tx, ty = pose
    return points @ np.array([[sx, sy], [-sy, sx]]) + [tx, ty]


def remove_pose(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    sx, sy, tx, ty = pose
    return (points - [tx, ty]) @ np.linalg.inv([[sx, sy], [-sy, sx]])


class AppearanceModel:
    """Appearance model and its search at one resolution."""

    def __init__(self, images: list, points: list, mean_shape: np.ndarray):
        self.mean_shape = mean_shape
        self._build_warp()
        self._build_model(images, points)
        self._learn_corrections(images, points)

    def _build_warp(self) -> None:
        """Triangulate the mean shape. Each pixel inside is a weighted mean of the 3 corners of its triangle."""
        triangles = Delaunay(self.mean_shape)
        low, high = np.floor(self.mean_shape.min(axis=0)), np.ceil(self.mean_shape.max(axis=0))
        pixels = np.mgrid[low[0]:high[0] + 1, low[1]:high[1] + 1].reshape(2, -1).T
        index = triangles.find_simplex(pixels)
        pixels, index = pixels[index >= 0], index[index >= 0]
        transform = triangles.transform[index]
        weights = np.einsum('nij,nj->ni', transform[:, :2], pixels - transform[:, 2])
        weights = np.column_stack([weights, 1 - weights.sum(axis=1)])
        rows = np.repeat(np.arange(len(pixels)), 3)
        self.warp = csr_matrix((weights.ravel(), (rows, triangles.simplices[index].ravel())),
                               shape=(len(pixels), len(self.mean_shape)))

    def _sample(self, image: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Grey levels of the image inside the points, warped to the mean shape."""
        pixels = (self.warp @ points).astype('float32')
        return cv2.remap(image, pixels[:, np.newaxis], None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).ravel()

    def _normalise(self, grey: np.ndarray) -> np.ndarray:
        """Remove the global lighting: offset beta and scaling alpha (equations 2 and 3)."""
        grey = grey - grey.mean(axis=-1, keepdims=True)
        alpha = grey @ self.mean_grey / len(self.mean_grey)
        return grey / alpha[..., np.newaxis]

    def _build_model(self, images: list, points: list) -> None:
        # Shape model (equation 1)
        shapes = np.array([remove_pose(fit_pose(self.mean_shape, p), p).ravel() for p in points])
        self.pca_shape = PCA(VARIANCE, svd_solver='full').fit(shapes)

        # Grey-level model (equation 4). The mean and the normalisation depend on each other, so we iterate.
        samples = np.array([self._sample(image, p) for image, p in zip(images, points)])
        self.mean_grey = (samples[0] - samples[0].mean()) / samples[0].std()
        for _ in range(10):
            grey = self._normalise(samples)
            mean = grey.mean(axis=0)
            self.mean_grey = (mean - mean.mean()) / mean.std()
        self.pca_grey = PCA(VARIANCE, svd_solver='full').fit(self._normalise(samples))

        # Combined model (equations 5 and 6)
        self.shape_weights = self._compute_shape_weights(images, points)
        b = np.array([self._encode_separately(image, p)[1] for image, p in zip(images, points)])
        self.pca_combined = PCA(VARIANCE, svd_solver='full').fit(b)

    def _compute_shape_weights(self, images: list, points: list) -> np.ndarray:
        """Change of the grey levels when each shape parameter moves by one unit (section 2.1)."""
        steps = 0.5 * np.sqrt(self.pca_shape.explained_variance_)
        changes = np.zeros((len(images), len(steps)))
        for i, (image, p) in enumerate(zip(images, points)):
            pose = fit_pose(self.mean_shape, p)
            shape = remove_pose(pose, p)
            grey = self._normalise(self._sample(image, p))
            for j, step in enumerate(steps):
                moved = shape + step * self.pca_shape.components_[j].reshape(-1, 2)
                moved_grey = self._normalise(self._sample(image, apply_pose(pose, moved)))
                changes[i, j] = np.linalg.norm(moved_grey - grey) / step
        return np.sqrt(np.mean(changes ** 2, axis=0))

    def _encode_separately(self, image: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pose and vector b of equation 5."""
        pose = fit_pose(self.mean_shape, points)
        b_shape = self.pca_shape.transform(remove_pose(pose, points).reshape(1, -1))[0]
        b_grey = self.pca_grey.transform(self._normalise(self._sample(image, points)).reshape(1, -1))[0]
        return pose, np.concatenate([self.shape_weights * b_shape, b_grey])

    def encode(self, image: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pose and appearance parameters c of a face with known landmarks (section 2.3)."""
        pose, b = self._encode_separately(image, points)
        return pose, self.pca_combined.transform(b.reshape(1, -1))[0]

    def decode(self, pose: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Landmarks in the image and grey levels made by the model (equation 7)."""
        b = self.pca_combined.inverse_transform(c.reshape(1, -1))[0]
        n = len(self.shape_weights)
        shape = self.pca_shape.inverse_transform((b[:n] / self.shape_weights).reshape(1, -1))[0]
        return apply_pose(pose, shape.reshape(-1, 2)), self.pca_grey.inverse_transform(b[n:].reshape(1, -1))[0]

    def _difference(self, image: np.ndarray, pose: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Difference between the image and the model, in the frame of the mean shape (section 3.2)."""
        points, model_grey = self.decode(pose, c)
        return self._normalise(self._sample(image, points)) - model_grey

    def _learn_corrections(self, images: list, points: list) -> None:
        """Move the model away from known faces and learn to predict the move from the difference (equation 12)."""
        rng = np.random.default_rng(0)
        # 0.5 standard deviation for c, 10% in scale and rotation, 2 pixels in translation
        limits = np.concatenate([[0.1, 0.1, 2, 2], 0.5 * np.sqrt(self.pca_combined.explained_variance_)])
        moves, differences = [], []
        for image, p in zip(images, points):
            true = np.concatenate(self.encode(image, p))
            for _ in range(NUM_DISPLACEMENTS):
                move = rng.uniform(-limits, limits)
                moved = true + move
                moves.append(move / limits)
                differences.append(self._difference(image, moved[:4], moved[4:]).astype('float32'))
        # There are more pixels than examples, so plain least squares would overfit: we use ridge regression.
        regression = Ridge(alpha=RIDGE, fit_intercept=False).fit(np.array(differences), np.array(moves))
        self.corrections = regression.coef_ * limits[:, np.newaxis]

    def search(self, image: np.ndarray, pose: np.ndarray, c: np.ndarray, max_iterations: int = 30) -> np.ndarray:
        """Correct the pose and c until the model stops getting closer to the image (section 3.3)."""
        params = np.concatenate([pose, c])
        difference = self._difference(image, params[:4], params[4:])
        for _ in range(max_iterations):
            step = self.corrections @ difference
            for k in (1, 1.5, 0.5, 0.25, 0.125):
                new = params - k * step
                new_difference = self._difference(image, new[:4], new[4:])
                if new_difference @ new_difference < difference @ difference:
                    params, difference = new, new_difference
                    break
            else:
                break       # no step helps: converged
        return self.decode(params[:4], params[4:])[0]


class PaperAam:
    """Appearance models at 3 resolutions. They are built from the given faces only."""

    def __init__(self, shapes: ShapeList):
        shapes.computeGlobalProcrustesAnalysis()
        self.mean_shape = shapes.mean_shape_centered
        self.scale = np.sqrt(NUM_PIXELS / ConvexHull(self.mean_shape).volume)      # volume is the area in 2D

        pyramids = [self._pyramid(shape.loadImg()) for shape in shapes]
        self.levels = []
        for level in range(NUM_LEVELS):
            zoom = self.scale / 2 ** level
            self.levels.append(AppearanceModel([pyramid[level] for pyramid in pyramids],
                                               [shape.points * zoom for shape in shapes], self.mean_shape * zoom))

    def _pyramid(self, image: np.ndarray) -> list:
        """The image at each resolution, from fine to coarse."""
        image = image.astype('float32')
        images = [cv2.resize(image, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)]
        while len(images) < NUM_LEVELS:
            images.append(cv2.pyrDown(images[-1]))
        return images

    def encode(self, image: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Appearance parameters c of a face with known landmarks."""
        return self.levels[0].encode(self._pyramid(image)[0], points * self.scale)[1]

    def place_on_eyes(self, points: np.ndarray) -> np.ndarray:
        """Mean shape moved onto the two eyes: the starting point of the search."""
        eyes = [[shape[LEFT_EYE].mean(axis=0), shape[RIGHT_EYE].mean(axis=0)] for shape in (self.mean_shape, points)]
        return apply_pose(fit_pose(np.array(eyes[0]), np.array(eyes[1])), self.mean_shape)

    def search(self, image: np.ndarray, start: np.ndarray) -> np.ndarray:
        """Find the landmarks of a face from a starting shape, from the coarse to the fine resolution."""
        pyramid, points = self._pyramid(image), start
        for level in reversed(range(NUM_LEVELS)):
            zoom, model = self.scale / 2 ** level, self.levels[level]
            pose, c = model.encode(pyramid[level], points * zoom)
            if level == NUM_LEVELS - 1:
                c = np.zeros_like(c)        # starts with the mean face
            points = model.search(pyramid[level], pose, c) / zoom
        return points


def main() -> None:
    parser = argparse.ArgumentParser(description='Train the AAM of the paper on 200 faces and search 4 other people')
    parser.add_argument('input_dir', help='input directory')
    parser.add_argument('--save', help='write the figure to this file instead of opening a window')
    args = parser.parse_args()

    shapes = ShapeList()
    shapes.loadDirCohnKanade(args.input_dir)
    people = np.random.permutation(np.unique([shape.subject_id for shape in shapes]))[:4]
    training = ShapeList()
    training.extend(np.random.permutation([shape for shape in shapes if shape.subject_id not in people])[:200])
    model = PaperAam(training)

    fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout='constrained')
    for column, person in zip(axes.T, people):
        face = [shape for shape in shapes if shape.subject_id == person][-1]
        start = model.place_on_eyes(face.points) + np.random.uniform(-15, 15, 2)
        found = model.search(face.loadImg(), start)
        for ax, points, name in zip(column, (start, found), ('start', 'after the search')):
            error = np.linalg.norm(points - face.points, axis=1).mean()
            ax.imshow(face.loadImg(), cmap='gray')
            ax.plot(*points.T, 'r.', markersize=4)
            ax.set_title(f'{name}: error {error:.1f} pixels')
            ax.axis('off')
    if args.save:
        fig.savefig(args.save, dpi=150)
    else:
        plt.show()


if __name__ == '__main__':
    main()
