# -*- coding: utf-8 -*-
"""`run_cnn_emotion.py --resume` must run only the experiments missing from the JSON."""

import json

import numpy as np

import run_cnn_emotion as rce


def test_resume_runs_only_missing(tmp_path, monkeypatch):
    done = {
        'suite_A_representation': dict.fromkeys(
            ['Tight Crop 64x64', 'Tight Crop 128x128', 'Tight Crop + CLAHE 96x96',
             'Face Margin Crop 96x96', 'AAM Warped Texture 96x96'], 'old'),
        'suite_B_imbalance': {'Unweighted (No Aug)': 'old'},
        'suite_C_architectures_subj_disjoint': dict.fromkeys(
            ['SimpleCNN (64x64)', 'VGG-FER CNN (96x96)', 'Mini-Xception (96x96)', 'TL: MobileNetV2 (128x128)',
             'TL: VGG16 (128x128)', 'TL: EfficientNetB0 (128x128)', 'Hybrid: VGG16 + AAM Shape',
             'Hybrid: MobileNetV2 + AAM Shape', 'Late Fusion: AAM-SVM + 5-CNN Ens'], 'old'),
        'suite_D_stratified_5fold': {},
    }
    out = tmp_path / 'cnn_emotion_results.json'
    out.write_text(json.dumps(done))
    names = np.array(['a'])
    np.savez(tmp_path / 'aam_warped_textures.npz', names=names, emotions=np.array(['Neutral']),
             X_shape=np.zeros((1, 2)), X_texture=np.zeros((1, 2)), warped_imgs_96=np.zeros((1, 96, 96)))
    data = {'X': None, 'names': names, 'y_emotion': np.array([0]), 'subjects': np.array([1])}
    ran = []
    monkeypatch.setattr(rce, 'RESULTS_DIR', str(tmp_path))
    monkeypatch.setattr(rce, 'load_ck_images', lambda **kw: data)
    monkeypatch.setattr(rce, 'run_cv_experiment', lambda exp_name, **kw: (ran.append(exp_name) or 'new', None))

    rce.main(['--resume'])

    assert ran == [
        'Imb: Unweighted + Aug', 'Imb: Undersample Neutral (16%) + Aug', 'Imb: Class Weights (Balanced) + Aug',
        'Strat5F: Mini-Xception (96x96)', 'Strat5F: TL: MobileNetV2 (128x128)', 'Strat5F: TL: VGG16 (128x128)',
    ]
    saved = json.loads(out.read_text())
    assert saved['suite_B_imbalance']['Unweighted (No Aug)'] == 'old'
    assert saved['suite_C_architectures_subj_disjoint'] == done['suite_C_architectures_subj_disjoint']
