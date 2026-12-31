# -*- coding: utf-8 -*-

"""Original, PCA-based Active Appearance Model (AAM) - Training application (bug-fixed)."""

import argparse
import os
import sys

import matplotlib.pyplot as plt

from aam_pca import AamModel


def _parse_n_components(val):
    if val is None or str(val).lower() == 'none':
        return None
    f = float(val)
    if f >= 1.0:
        return int(f)
    return f


def main(argv):
    plt.close('all')

    parser = argparse.ArgumentParser(
        description='Train an AAM model using all or N randomly selected aligned shapes from the '
                    'Cohn-Kanade re-organized dataset'
    )
    parser.add_argument('input_dir', help='input directory')
    parser.add_argument(
        '-N', '--num_shapes', type=int, default=None,
        help='number of shapes to read and process (leave empty to use all shapes)'
    )
    parser.add_argument('-O', '--out_model', type=str, default=None, help='save AAM model to output file')
    parser.add_argument(
        '--n_components_shape', default='0.98',
        help='Number of shape components (float in (0,1) for variance ratio or int >= 1; default: 0.98).'
    )
    parser.add_argument(
        '--n_components_texture', default='0.98',
        help='Number of texture components (float in (0,1) for variance ratio or int >= 1; default: 0.98).'
    )
    parser.add_argument('--seed', type=int, default=42, help='random seed when subsampling shapes')

    if len(argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args(argv[1:])
    input_dir = os.path.abspath(args.input_dir)
    num_shapes = args.num_shapes
    out_model = args.out_model
    n_components_shape = _parse_n_components(args.n_components_shape)
    n_components_texture = _parse_n_components(args.n_components_texture)

    print('*** Training AAM model ***')
    print(f'... input_dir: "{input_dir}"')
    print(f'... num_shapes: {"ALL" if num_shapes is None else num_shapes}')
    print(f'... out_model: {"DON\'T SAVE" if out_model is None else out_model}')
    print(f'... n_components_shape: {n_components_shape}')
    print(f'... n_components_texture: {n_components_texture}')

    model = AamModel(n_components_shape=n_components_shape, n_components_texture=n_components_texture)
    model.loadDirCohnKanade(input_dir=input_dir, num_shapes=num_shapes, seed=args.seed)
    model.buildModel()
    if out_model is not None:
        model.save(out_model)


if __name__ == '__main__':
    main(sys.argv)
