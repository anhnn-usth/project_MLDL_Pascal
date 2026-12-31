"""Baseline: linear SVM on the AAM parameters written by aam_orange_data_builder.py."""

import os

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from evaluation import LABELS, RESULTS_DIR, load_genders, save_scores, split_by_person


def main() -> None:
    table = pd.read_csv(os.path.join(RESULTS_DIR, 'cohn-kanade-organised-aam.tab'), sep='\t')
    features = [c for c in table.columns if c[0] in 'st' and c[1:].isdigit()]   # s00, s01... t00, t01...
    people = table['D#subject'].str.replace('Subject', '').astype(int)
    labels = {'emotion': table['D#emotion'], 'gender': people.map(load_genders())}

    for task, label in labels.items():
        keep = label.isin(LABELS[task])     # drops the 18 '???' emotions
        X = table.loc[keep, features].to_numpy()
        y = label[keep].map(LABELS[task].index).to_numpy()
        y_pred = np.zeros_like(y)
        for train, test in split_by_person(y, people[keep].to_numpy()):
            svm = make_pipeline(StandardScaler(), SVC(kernel='linear'))
            y_pred[test] = svm.fit(X[train], y[train]).predict(X[test])
        save_scores('svm', task, y, y_pred)


if __name__ == '__main__':
    main()
