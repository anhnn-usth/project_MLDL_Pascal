# -*- coding: utf-8 -*-

"""AAM-based face data builder for Orange Data Mining (bug-fixed & gender-extended)."""

import argparse
import csv
import itertools
import os
import sys

import matplotlib.pyplot as plt

from aam_pca import AamModel
from cohn_kanade_gender_update import _g_ck_gender_dict, _g_ck_genders


def load_gender_map(gender_csv=None):
    """Load official Cohn-Kanade gender mapping from cohn_kanade_gender_update.py (or optional CSV)."""
    if gender_csv is None:
        return {int(sid): _g_ck_gender_dict[code] for sid, code in _g_ck_genders.items()}
    gender_map = {}
    with open(gender_csv, 'r', newline='') as f:
        for row in csv.DictReader(f):
            gender_map[int(row['subject_id'])] = row['gender']
    return gender_map


def AamCreateOrangeData(model, out_tabfile, gender_map=None):
    sd = [f's{k:02d}' for k in range(model.getNumShapeParams())]
    td = [f't{k:02d}' for k in range(model.getNumTextureParams())]

    os.makedirs(os.path.dirname(os.path.abspath(out_tabfile)), exist_ok=True)
    with open(out_tabfile, 'w') as f:
        header = 'mS#name\t' + '\t'.join(itertools.chain(sd, td)) + '\tD#subject\tD#emotion'
        if gender_map is not None:
            header += '\tD#gender'
        f.write(header + '\n')

        for k in range(len(model)):
            aligned_points, _ = model.getAlignedPoints(k, dst_shape=model.mean_shape_centered)
            shape_data = aligned_points.flatten()

            aligned_texture = model._computeMeanShapeAlignedTexture(k)
            texture_data = aligned_texture.compressed()

            sp = model.shapeDataVecToParams(shape_data)
            tp = model.textureDataVecToParams(texture_data)

            row = (
                model[k].name
                + '\t'
                + '\t'.join(map('{}'.format, itertools.chain(sp, tp)))
                + f'\tSubject{model[k].subject_id:02d}'
                + f'\t{model[k].emotion_label}'
            )
            if gender_map is not None:
                row += f'\t{gender_map[model[k].subject_id]}'
            f.write(row + '\n')


def main(argv):
    plt.close('all')

    parser = argparse.ArgumentParser(description='Build learning data file from AAM model for Orange Data Mining')
    parser.add_argument('in_model', help='input AAM model')
    parser.add_argument('out_datafile', help='output .tab data file')
    parser.add_argument('--input_dir', default=None, help='optional image directory if model moved')
    parser.add_argument(
        '--gender_csv', default=None,
        help='optional CSV overriding official cohn_kanade_gender_update.py labels'
    )
    parser.add_argument('--no_gender', action='store_true', help='omit D#gender column from output .tab')
    parser.add_argument('--show_reconstruction', action='store_true', help='display sample reconstruction plot')

    if len(argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args(argv[1:])
    in_model = os.path.abspath(args.in_model)
    out_datafile = os.path.abspath(args.out_datafile)

    print('*** Building Orange data ***')
    print(f'... in_model: "{in_model}"')
    print(f'... out_datafile: "{out_datafile}"')

    model = AamModel.load(in_model, input_dir=args.input_dir)
    gender_map = None if args.no_gender else load_gender_map(args.gender_csv)

    if args.show_reconstruction and len(model) > 0:
        model.testReconstruction(min(15, len(model) - 1))
        plt.show()

    AamCreateOrangeData(model, out_datafile, gender_map=gender_map)
    print(f'... wrote {len(model)} instances to {out_datafile}')


if __name__ == '__main__':
    main(sys.argv)
