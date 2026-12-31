# -*- coding: utf-8 -*-

"""Original, PCA-based Active Appearance Model (AAM) - Testing application (bug-fixed)."""

import argparse
import os
import sys

import matplotlib.pyplot as plt

from aam_pca import AamModel


def main(argv):
    plt.close('all')

    parser = argparse.ArgumentParser(description='Load an AAM model, fit and display reconstruction tests')
    parser.add_argument('aam_model', type=str, help='AAM model to load')
    parser.add_argument('--input_dir', help='input directory for training/testing data')
    parser.add_argument('--n', default=6, type=int, help='shape index to test (default: 6)')
    parser.add_argument('--save_dir', default=None, type=str, help='optional directory to save figures headlessly')

    if len(argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args(argv[1:])
    aam_model = os.path.abspath(args.aam_model)
    input_dir = os.path.abspath(args.input_dir) if args.input_dir is not None else None
    n = args.n

    print('*** Testing AAM model ***')
    print(f'... aam_model: "{aam_model}"')
    print(f'... input_dir: "{input_dir}"')
    print(f'... n: {n}')

    model = AamModel.load(aam_model, input_dir)
    assert 0 <= n < len(model), f'Shape index n={n} out of bounds [0, {len(model) - 1}]'

    figs = [
        ('texture_model.png', model.displayTextureModel()),
        ('shape_model.png', model.displayShapeModel()),
        ('rec_full.png', model.testReconstruction(n, None, None)),
        ('rec_shape3.png', model.testReconstruction(n, 3, None)),
        ('rec_texture3.png', model.testReconstruction(n, None, 3)),
        ('rec_shape3_texture3.png', model.testReconstruction(n, 3, 3)),
    ]

    if args.save_dir is not None:
        os.makedirs(args.save_dir, exist_ok=True)
        for fname, fig in figs:
            fig.savefig(os.path.join(args.save_dir, fname), dpi=150, bbox_inches='tight')
        plt.close('all')
    else:
        plt.show()


if __name__ == '__main__':
    main(sys.argv)
