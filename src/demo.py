"""Show random faces of people the CNN has never seen, with the predicted and the true label.

    python src/demo.py emotion
    python src/demo.py gender --model mobilenet
"""

import argparse
import os

import keras
import matplotlib.pyplot as plt
import numpy as np

from evaluation import LABELS, RESULTS_DIR, split_by_person
from train_cnn import MODELS, load_faces


def main() -> None:
    parser = argparse.ArgumentParser(description='Demo of a CNN trained by train_cnn.py')
    parser.add_argument('task', choices=LABELS)
    parser.add_argument('--model', choices=MODELS, default='vgg')
    parser.add_argument('--save', help='write the figure to this file instead of opening a window')
    args = parser.parse_args()

    X, y, people = load_faces(args.task)
    labels = LABELS[args.task]
    test = split_by_person(y, people)[0][1]     # the saved model was trained without these people
    model = keras.models.load_model(os.path.join(RESULTS_DIR, f'{args.task}_{args.model}.keras'))

    # 14 faces with every class shown: 2 per emotion or 7 per gender
    picks = np.concatenate([
        np.random.choice(test[y[test] == c], 14 // len(labels), replace=False) for c in range(len(labels))
    ])
    probabilities = model.predict(X[picks], verbose=0)

    fig, axes = plt.subplots(2, 7, figsize=(14, 5.5), layout='constrained')
    for ax, i, p in zip(axes.flat, picks, probabilities):
        guess = p.argmax()
        ax.imshow(X[i, :, :, 0], cmap='gray')
        ax.set_title(f'{labels[guess]} {p[guess]:.0%}\n(true: {labels[y[i]]})',
                     color='green' if guess == y[i] else 'red', fontsize=10)
        ax.axis('off')
    fig.suptitle(f'{args.task}: people never seen during training')
    if args.save:
        fig.savefig(args.save, dpi=150)
    else:
        plt.show()


if __name__ == '__main__':
    main()
