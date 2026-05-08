"""
SignaLearn - Transfer Learning based Offline Signature Verification
Paper: "Transfer learning based approach for reliable handwritten signature
verification with SignaLearn"
Datasets: BHSig260 (Bengali), CEDAR, UTSig (Persian)
"""

import os
import re
import sys
import json
import time
import pickle
import argparse
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from glob import glob
from tqdm import tqdm
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, roc_curve, auc,
                              classification_report)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                               GradientBoostingClassifier, AdaBoostClassifier)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from statsmodels.stats.contingency_tables import mcnemar
from xgboost import XGBClassifier
from scipy.stats import chi2

import tensorflow as tf
from tensorflow.keras.applications import VGG19
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (GlobalAveragePooling2D, Dense, Dropout,
                                      Flatten, BatchNormalization)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                         ReduceLROnPlateau, CSVLogger)
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
BASE_DATA   = "/home/projectwork/Desktop/Data"
BASE_OUT    = "/home/projectwork/Desktop/SignaLearn_Output"
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
EPOCHS      = 50
SEED        = 42
TEST_RATIO  = 0.1   # 9:1 split as in paper
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATASET_PATHS = {
    "BHSig260_Bengali": os.path.join(BASE_DATA, "BHSig260", "BHSig260-Bengali", "BHSig260-Bengali"),
    "CEDAR":            os.path.join(BASE_DATA, "CEDAR"),
    "UTSig":            os.path.join(BASE_DATA, "UTSig"),
}


# ─────────────────────────────────────────────
# DATASET LOADERS
# ─────────────────────────────────────────────

def load_bhsig260(root):
    """
    Each subject folder (1-100) contains images.
    Genuine: filename contains '-G-' or 'G-' pattern (not forged)
    Forged:  filename contains '-F-' or 'F-' pattern
    Flexible regex matching.
    """
    images, labels, subjects = [], [], []
    subject_dirs = sorted([d for d in os.listdir(root)
                           if os.path.isdir(os.path.join(root, d))],
                          key=lambda x: int(re.sub(r'\D', '', x) or 0))
    for sid, sdir in enumerate(subject_dirs):
        spath = os.path.join(root, sdir)
        for fname in os.listdir(spath):
            fpath = os.path.join(spath, fname)
            if not fname.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp')):
                continue
            fname_up = fname.upper()
            # Genuine: has '-G-' or ends pattern like B-S-N or H-S-N
            # Forged:  has '-F-' or ends pattern like B-F-N or H-F-N
            if '-F-' in fname_up or re.search(r'[_\-]F[_\-]', fname_up):
                labels.append(0)   # 0 = forged
            else:
                labels.append(1)   # 1 = genuine
            images.append(fpath)
            subjects.append(sid)
    print(f"  BHSig260 Bengali: {len(images)} images | "
          f"Genuine={labels.count(1)} | Forged={labels.count(0)}")
    return images, labels, subjects


def load_cedar(root):
    """
    CEDAR dataset loader - handles multiple folder structures:
    Structure A: subject folders (1-55) with original_X_Y.png / forgeries_X_Y.png
    Structure B: full_org/ and full_forg/ top-level folders
    Structure C: genuine/ and forged/ subfolders inside each subject folder
    """
    images, labels, subjects = [], [], []
    IMG_EXTS = ('.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp')

    def is_image(fname):
        return fname.lower().endswith(IMG_EXTS)

    entries = os.listdir(root)

    # Structure B: top-level genuine/forged folders
    top_genuine_dirs = [d for d in entries if d.lower() in ('full_org', 'genuine', 'real', 'original')]
    top_forged_dirs  = [d for d in entries if d.lower() in ('full_forg', 'forged', 'forgery', 'forgeries', 'fake')]

    if top_genuine_dirs or top_forged_dirs:
        for gdir in top_genuine_dirs:
            gpath = os.path.join(root, gdir)
            for fname in os.listdir(gpath):
                if is_image(fname):
                    images.append(os.path.join(gpath, fname))
                    labels.append(1)
                    subjects.append(0)
        for fdir in top_forged_dirs:
            fpath = os.path.join(root, fdir)
            for fname in os.listdir(fpath):
                if is_image(fname):
                    images.append(os.path.join(fpath, fname))
                    labels.append(0)
                    subjects.append(0)
    else:
        # Structure A / C: numbered subject folders
        subject_dirs = sorted([d for d in entries
                               if os.path.isdir(os.path.join(root, d))],
                              key=lambda x: int(re.sub(r'\D', '', x) or 0))
        for sid, sdir in enumerate(subject_dirs):
            spath = os.path.join(root, sdir)
            sub_entries = os.listdir(spath)

            # Structure C: genuine/ forged/ subfolders inside subject folder
            sub_genuine = [d for d in sub_entries if d.lower() in ('genuine', 'original', 'real', 'org')]
            sub_forged  = [d for d in sub_entries if d.lower() in ('forged', 'forgery', 'forgeries', 'fake')]

            if sub_genuine or sub_forged:
                for gdir in sub_genuine:
                    for fname in os.listdir(os.path.join(spath, gdir)):
                        if is_image(fname):
                            images.append(os.path.join(spath, gdir, fname))
                            labels.append(1); subjects.append(sid)
                for fdir in sub_forged:
                    for fname in os.listdir(os.path.join(spath, fdir)):
                        if is_image(fname):
                            images.append(os.path.join(spath, fdir, fname))
                            labels.append(0); subjects.append(sid)
            else:
                # Structure A: files directly in subject folder, named original_X / forgeries_X
                for fname in sub_entries:
                    fpath = os.path.join(spath, fname)
                    if not os.path.isfile(fpath) or not is_image(fname):
                        continue
                    fname_low = fname.lower()
                    if any(k in fname_low for k in ('original', 'genuine', '_org', '-org')):
                        labels.append(1); images.append(fpath); subjects.append(sid)
                    elif any(k in fname_low for k in ('forg', 'fake', '_fk', '-fk')):
                        labels.append(0); images.append(fpath); subjects.append(sid)

    print(f"  CEDAR: {len(images)} images | "
          f"Genuine={labels.count(1)} | Forged={labels.count(0)}")
    if labels.count(0) == 0:
        print("  [WARN] No forged images found! Check folder names in:", root)
        print("  Subfolders found:", os.listdir(root)[:10])
    return images, labels, subjects


def load_utsig(root):
    """
    Genuine/1..115 = label 1
    Forgery/Simple/1..115, Forgery/Skilled/1..115, Forgery/Opposite Hand/1..115 = label 0
    """
    images, labels, subjects = [], [], []

    def collect(folder, label):
        if not os.path.isdir(folder):
            return
        subject_dirs = sorted([d for d in os.listdir(folder)
                               if os.path.isdir(os.path.join(folder, d))],
                              key=lambda x: int(re.sub(r'\D', '', x) or 0))
        for sid, sdir in enumerate(subject_dirs):
            spath = os.path.join(folder, sdir)
            for fname in os.listdir(spath):
                fpath = os.path.join(spath, fname)
                if not fname.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp')):
                    continue
                images.append(fpath)
                labels.append(label)
                subjects.append(sid)

    collect(os.path.join(root, "Genuine"), 1)
    for sub in ["Simple", "Skilled", "Opposite Hand"]:
        collect(os.path.join(root, "Forgery", sub), 0)

    print(f"  UTSig: {len(images)} images | "
          f"Genuine={labels.count(1)} | Forged={labels.count(0)}")
    return images, labels, subjects


# ─────────────────────────────────────────────
# IMAGE PREPROCESSING
# ─────────────────────────────────────────────

def preprocess_image(path):
    img = load_img(path, target_size=IMG_SIZE, color_mode='rgb')
    arr = img_to_array(img) / 255.0
    return arr


def load_images_parallel(paths, desc="Loading"):
    arrays = []
    for p in tqdm(paths, desc=desc):
        try:
            arrays.append(preprocess_image(p))
        except Exception as e:
            print(f"  [WARN] Could not load {p}: {e}")
            arrays.append(np.zeros((*IMG_SIZE, 3), dtype=np.float32))
    return np.array(arrays, dtype=np.float32)


# ─────────────────────────────────────────────
# VGG19 FEATURE EXTRACTOR  (fine-tunable)
# ─────────────────────────────────────────────

def build_vgg19_extractor(out_dir, dataset_name):
    """
    Build VGG19 fine-tuning model + feature extractor.
    Fine-tune top conv block (block5) + new head.
    Returns: fine_tune_model, feature_extractor_model
    """
    base = VGG19(weights='imagenet', include_top=False,
                 input_shape=(*IMG_SIZE, 3))

    # Freeze all except last conv block (block5)
    for layer in base.layers:
        layer.trainable = False
    for layer in base.layers:
        if layer.name.startswith('block5'):
            layer.trainable = True

    x = base.output
    x = GlobalAveragePooling2D()(x)
    feat_out = x                           # Feature vector (for ML classifiers)

    # Classification head (for fine-tuning only)
    x2 = Dense(512, activation='relu')(feat_out)
    x2 = BatchNormalization()(x2)
    x2 = Dropout(0.5)(x2)
    x2 = Dense(256, activation='relu')(x2)
    x2 = BatchNormalization()(x2)
    x2 = Dropout(0.3)(x2)
    out = Dense(1, activation='sigmoid')(x2)

    fine_tune_model = Model(inputs=base.input, outputs=out)
    feature_extractor = Model(inputs=base.input, outputs=feat_out)

    fine_tune_model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return fine_tune_model, feature_extractor


# ─────────────────────────────────────────────
# CLASSIFIER DEFINITIONS + HYPERPARAMETER GRIDS
# ─────────────────────────────────────────────

def get_classifiers():
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=SEED),
            {"C": [0.01, 0.1, 1, 10], "solver": ["lbfgs", "liblinear"]}
        ),
        "Support Vector Machine": (
            SVC(probability=True, random_state=SEED),
            {"C": [0.1, 1, 10], "kernel": ["rbf", "linear"], "gamma": ["scale", "auto"]}
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"max_depth": [5, 10, 20, None], "min_samples_split": [2, 5],
             "min_samples_leaf": [1, 2]}
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"n_estimators": [100, 200], "max_depth": [10, 20, 30, None],
             "min_samples_split": [2, 5], "min_samples_leaf": [1, 2]}
        ),
        "K-Nearest Neighbors": (
            KNeighborsClassifier(n_jobs=-1),
            {"n_neighbors": [3, 5, 7], "weights": ["uniform", "distance"],
             "metric": ["euclidean", "minkowski"]}
        ),
        "Naive Bayes": (
            GaussianNB(),
            {"var_smoothing": [1e-9, 1e-8, 1e-7]}
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=SEED),
            {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1],
             "max_depth": [3, 5]}
        ),
        "AdaBoost": (
            AdaBoostClassifier(random_state=SEED),
            {"n_estimators": [50, 100, 200], "learning_rate": [0.5, 1.0]}
        ),
        "Extra Trees": (
            ExtraTreesClassifier(random_state=SEED, n_jobs=-1),
            {"n_estimators": [100, 200], "max_depth": [10, 20, None],
             "min_samples_split": [2, 5], "min_samples_leaf": [1, 2]}
        ),
        "XGBoost": (
            XGBClassifier(random_state=SEED, eval_metric='logloss',
                          use_label_encoder=False, n_jobs=-1),
            {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1],
             "max_depth": [3, 5, 7]}
        ),
    }


# ─────────────────────────────────────────────
# MCNEMAR TEST
# ─────────────────────────────────────────────

def mcnemar_test(y_true, pred_best, pred_other):
    """
    McNemar test comparing best classifier vs another.
    Returns p-value with Bonferroni correction.
    """
    n = len(y_true)
    correct_best  = (np.array(pred_best)  == np.array(y_true))
    correct_other = (np.array(pred_other) == np.array(y_true))
    b = np.sum( correct_best & ~correct_other)
    c = np.sum(~correct_best &  correct_other)
    if b + c == 0:
        return 1.0
    # McNemar chi-square with continuity correction
    chi2_stat = (abs(b - c) - 1)**2 / (b + c)
    p = 1 - chi2.cdf(chi2_stat, df=1)
    return p


# ─────────────────────────────────────────────
# PLOTTING HELPERS
# ─────────────────────────────────────────────

def plot_confusion_matrix(cm, clf_name, dataset_name, out_dir):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Forgery', 'Genuine'],
                yticklabels=['Forgery', 'Genuine'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix for {clf_name}')
    fname = f"cm_{clf_name.replace(' ', '_')}_{dataset_name}.png"
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, fname), dpi=150)
    plt.close(fig)


def plot_roc_all(y_test, proba_dict, dataset_name, out_dir):
    fig, ax = plt.subplots(figsize=(9, 7))
    for name, proba in proba_dict.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f'{name} (AUC={roc_auc:.3f})')
    ax.plot([0,1],[0,1],'k--', label='Random Classifier')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve – {dataset_name}')
    ax.legend(fontsize=7, loc='lower right')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'roc_{dataset_name}.png'), dpi=150)
    plt.close(fig)


def plot_classifier_bar(results_df, dataset_name, out_dir):
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(results_df)))
    ax.barh(results_df['Classifier'], results_df['Accuracy'] / 100, color=colors)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel('Accuracy')
    ax.set_title(f'Classifier Performance – {dataset_name}')
    ax.grid(True, axis='x', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'bar_{dataset_name}.png'), dpi=150)
    plt.close(fig)


def plot_feature_heatmap(importance_dict, top_n, dataset_name, out_dir):
    """importance_dict: {clf_name: feature_importance_array}"""
    clf_names = list(importance_dict.keys())
    # Get top_n feature indices from best classifier
    best_name = clf_names[0]
    best_imp  = importance_dict[best_name]
    top_idx   = np.argsort(best_imp)[-top_n:][::-1]

    matrix = np.zeros((len(clf_names), top_n))
    for i, name in enumerate(clf_names):
        imp = importance_dict[name]
        if len(imp) > 0:
            row = imp[top_idx]
            row = row / (row.max() + 1e-10)
            matrix[i] = row

    fig, ax = plt.subplots(figsize=(16, 6))
    sns.heatmap(matrix, ax=ax, cmap='YlOrRd',
                xticklabels=[f'F{i}' for i in top_idx],
                yticklabels=clf_names)
    ax.set_title(f'Top {top_n} Feature Importances – {dataset_name}')
    ax.set_xlabel('Features')
    ax.set_ylabel('Classifier')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'heatmap_{dataset_name}.png'), dpi=150)
    plt.close(fig)


def plot_top20_features(importance_array, dataset_name, out_dir, clf_name="Random Forest"):
    top_idx = np.argsort(importance_array)[-20:][::-1]
    top_val = importance_array[top_idx]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh([f'Feature {i}' for i in top_idx], top_val, color='steelblue')
    ax.set_xlabel('Importance')
    ax.set_title(f'Top 20 Features ({clf_name}) – {dataset_name}')
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'top20_{dataset_name}.png'), dpi=150)
    plt.close(fig)


def plot_subject_wise(subject_accs, dataset_name, out_dir):
    subjects = list(subject_accs.keys())
    accs     = [subject_accs[s] for s in subjects]
    colors   = plt.cm.viridis(np.linspace(0, 1, len(subjects)))
    fig, ax  = plt.subplots(figsize=(max(12, len(subjects)//4), 5))
    ax.bar(range(len(subjects)), accs, color=colors, width=0.8)
    ax.set_xticks(range(len(subjects)))
    ax.set_xticklabels([str(s) for s in subjects], fontsize=5, rotation=90)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel('Subject ID')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'Subject-wise Accuracy – {dataset_name}')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'subject_{dataset_name}.png'), dpi=150)
    plt.close(fig)


def plot_tsne(features, labels, preds, dataset_name, out_dir):
    from sklearn.manifold import TSNE
    print(f"  Running t-SNE for {dataset_name}...")
    tsne = TSNE(n_components=2, random_state=SEED, perplexity=30, max_iter=1000)
    emb  = tsne.fit_transform(features)

    fig, ax = plt.subplots(figsize=(9, 7))
    labels  = np.array(labels)
    preds   = np.array(preds)
    correct = (preds == labels)

    colors = np.where(preds == 0, 'red', 'blue')
    markers_arr = np.where(correct, 'o', 'X')

    for lbl, col, mark, desc in [
        (None, 'red',    'o', 'Predicted Forgery'),
        (None, 'blue',   'o', 'Predicted Genuine'),
        (None, 'yellow', 'X', 'Misclassified'),
    ]:
        pass

    # scatter
    for i in range(len(emb)):
        clr = colors[i]
        mk  = markers_arr[i]
        ax.scatter(emb[i, 0], emb[i, 1], c=clr, marker=mk,
                   s=20, alpha=0.7, edgecolors='none')

    from matplotlib.lines import Line2D
    legend_els = [
        Line2D([0],[0], marker='o', color='w', markerfacecolor='red',  markersize=8, label='Predicted Forgery'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor='blue', markersize=8, label='Predicted Genuine'),
        Line2D([0],[0], marker='X', color='w', markerfacecolor='yellow', markeredgecolor='gray', markersize=8, label='Misclassified'),
    ]
    ax.legend(handles=legend_els, fontsize=8)
    ax.set_title(f't-SNE – {dataset_name}')
    ax.set_xlabel('t-SNE Component 1')
    ax.set_ylabel('t-SNE Component 2')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'tsne_{dataset_name}.png'), dpi=150)
    plt.close(fig)


# ─────────────────────────────────────────────
# FEATURE EXTRACTION (with caching)
# ─────────────────────────────────────────────

def extract_features(extractor, images_arr, cache_path=None):
    if cache_path and os.path.exists(cache_path):
        print(f"  Loading cached features from {cache_path}")
        return np.load(cache_path)
    print("  Extracting VGG19 features...")
    feats = extractor.predict(images_arr, batch_size=32, verbose=1)
    if cache_path:
        np.save(cache_path, feats)
        print(f"  Features cached to {cache_path}")
    return feats


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def run_dataset(dataset_name, loader_fn, data_root, args):
    print(f"\n{'='*60}")
    print(f"  DATASET: {dataset_name}")
    print(f"{'='*60}")

    out_dir = os.path.join(BASE_OUT, dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    # ── 1. Load paths & labels ──
    images, labels, subjects = loader_fn(data_root)
    images  = np.array(images)
    labels  = np.array(labels)
    subjects = np.array(subjects)

    # ── 2. Validate labels before split ──
    unique_lbls = np.unique(labels)
    if len(unique_lbls) < 2:
        print(f"  [ERROR] {dataset_name} has only 1 class (labels: {unique_lbls}). Skipping dataset.")
        print(f"  Check your data folder — both genuine AND forged images must be present.")
        return pd.DataFrame()

    # ── 2. Train/test split (9:1, stratified) ──
    X_train_p, X_test_p, y_train, y_test, s_train, s_test = train_test_split(
        images, labels, subjects,
        test_size=TEST_RATIO, random_state=SEED, stratify=labels
    )

    # ── 3. Load images ──
    cache_img_train = os.path.join(out_dir, 'img_train.npy')
    cache_img_test  = os.path.join(out_dir, 'img_test.npy')

    if os.path.exists(cache_img_train) and not args.force_reload:
        print("  Loading cached image arrays...")
        X_train_img = np.load(cache_img_train)
        X_test_img  = np.load(cache_img_test)
    else:
        X_train_img = load_images_parallel(X_train_p, "Train images")
        X_test_img  = load_images_parallel(X_test_p,  "Test images")
        np.save(cache_img_train, X_train_img)
        np.save(cache_img_test,  X_test_img)

    # ── 4. VGG19 fine-tuning ──
    model_path  = os.path.join(out_dir, 'vgg19_finetuned.weights.h5')
    ft_model, feat_extractor = build_vgg19_extractor(out_dir, dataset_name)

    if os.path.exists(model_path) and not args.retrain_vgg:
        print(f"  Loading saved VGG19 from {model_path}")
        ft_model.load_weights(model_path)
    else:
        print("  Fine-tuning VGG19...")
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True,
                          verbose=1),
            ModelCheckpoint(model_path, monitor='val_accuracy', save_best_only=True,
                            save_weights_only=True, verbose=0),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3,
                              min_lr=1e-7, verbose=1),
            CSVLogger(os.path.join(out_dir, 'training_log.csv'), append=True),
        ]
        ft_model.fit(
            X_train_img, y_train,
            validation_split=0.1,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1
        )
        ft_model.load_weights(model_path)   # restore best

    # Sync weights to feature extractor
    for feat_layer in feat_extractor.layers:
        try:
            shared = ft_model.get_layer(feat_layer.name)
            feat_layer.set_weights(shared.get_weights())
        except Exception:
            pass

    # ── 5. Feature Extraction ──
    feat_train = extract_features(feat_extractor, X_train_img,
                                   os.path.join(out_dir, 'feat_train.npy'))
    feat_test  = extract_features(feat_extractor, X_test_img,
                                   os.path.join(out_dir, 'feat_test.npy'))

    # Scale features
    scaler = StandardScaler()
    feat_train_sc = scaler.fit_transform(feat_train)
    feat_test_sc  = scaler.transform(feat_test)
    with open(os.path.join(out_dir, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)

    # ── 6. Classifier Training ──
    classifiers = get_classifiers()
    results     = []
    trained_clfs = {}
    proba_dict   = {}
    pred_dict    = {}
    importance_dict = {}

    # Decide whether GridSearchCV is feasible
    unique_classes, class_counts = np.unique(y_train, return_counts=True)
    min_class_count = int(class_counts.min())
    use_gridsearch = (min_class_count >= 10)
    if use_gridsearch:
        n_splits = min(5, min_class_count // 2)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        print(f"  Using GridSearchCV with {n_splits}-fold CV")
    else:
        print(f"  [INFO] Small dataset (min class={min_class_count}), skipping GridSearch -> direct fit")

    for clf_name, (clf, param_grid) in classifiers.items():
        clf_cache = os.path.join(out_dir, f'clf_{clf_name.replace(" ","_")}.pkl')
        if os.path.exists(clf_cache) and not args.retrain_clf:
            print(f"  [SKIP] Loading cached {clf_name}")
            with open(clf_cache, 'rb') as f:
                best_clf = pickle.load(f)
        else:
            print(f"  Training {clf_name}...")
            if use_gridsearch:
                try:
                    gs = GridSearchCV(clf, param_grid, cv=cv, scoring='accuracy',
                                      n_jobs=-1, verbose=0, error_score=0.0)
                    gs.fit(feat_train_sc, y_train)
                    best_clf = gs.best_estimator_
                    print(f"    Best params: {gs.best_params_}")
                except Exception as e:
                    print(f"    [WARN] GridSearch failed ({e}), direct fit...")
                    best_clf = clf
                    best_clf.fit(feat_train_sc, y_train)
            else:
                best_clf = clf
                best_clf.fit(feat_train_sc, y_train)
            with open(clf_cache, 'wb') as f:
                pickle.dump(best_clf, f)

        trained_clfs[clf_name] = best_clf
        y_pred = best_clf.predict(feat_test_sc)
        pred_dict[clf_name] = y_pred

        if hasattr(best_clf, 'predict_proba'):
            proba = best_clf.predict_proba(feat_test_sc)[:, 1]
        else:
            proba = best_clf.decision_function(feat_test_sc)
            proba = (proba - proba.min()) / (proba.max() - proba.min() + 1e-10)
        proba_dict[clf_name] = proba

        acc = accuracy_score(y_test, y_pred) * 100
        results.append({'Classifier': clf_name, 'Accuracy': round(acc, 3)})
        print(f"    Accuracy: {acc:.3f}%")
        plot_confusion_matrix(confusion_matrix(y_test, y_pred),
                               clf_name, dataset_name, out_dir)

        # Feature importances
        if hasattr(best_clf, 'feature_importances_'):
            importance_dict[clf_name] = best_clf.feature_importances_
        elif hasattr(best_clf, 'coef_'):
            importance_dict[clf_name] = np.abs(best_clf.coef_[0])
        else:
            importance_dict[clf_name] = np.zeros(feat_train_sc.shape[1])

    # ── 7. McNemar test ──
    results_df = pd.DataFrame(results).sort_values('Accuracy', ascending=False)
    best_clf_name  = results_df.iloc[0]['Classifier']
    best_pred      = pred_dict[best_clf_name]
    bonferroni_n   = len(classifiers) - 1

    p_values, significant = [], []
    for row in results_df.itertuples():
        if row.Classifier == best_clf_name:
            p_values.append('-')
            significant.append('-')
        else:
            p = mcnemar_test(y_test, best_pred, pred_dict[row.Classifier])
            p_corr = min(p * bonferroni_n, 1.0)
            p_values.append(round(p_corr, 6))
            significant.append('Yes' if p_corr < 0.05 else 'No')

    results_df['p-value']     = p_values
    results_df['Significant'] = significant
    results_df.to_csv(os.path.join(out_dir, f'results_{dataset_name}.csv'), index=False)
    print(f"\n  Results Table:\n{results_df.to_string(index=False)}")

    # ── 8. Best classifier metrics ──
    best_clf_obj = trained_clfs[best_clf_name]
    y_pred_best  = best_pred
    print(f"\n  Best Classifier: {best_clf_name}")
    print(classification_report(y_test, y_pred_best,
                                  target_names=['Forged', 'Genuine']))

    # ── 9. Plots ──
    plot_roc_all(y_test, proba_dict, dataset_name, out_dir)
    plot_classifier_bar(results_df[['Classifier','Accuracy']].copy(), dataset_name, out_dir)
    if importance_dict:
        plot_feature_heatmap(importance_dict, 30, dataset_name, out_dir)
        best_imp = importance_dict.get(best_clf_name, np.zeros(1))
        if best_imp.max() > 0:
            plot_top20_features(best_imp, dataset_name, out_dir, best_clf_name)

    # ── 10. Subject-wise evaluation ──
    print(f"\n  Running subject-wise evaluation...")
    unique_subjects = np.unique(subjects)
    subject_accs    = {}

    all_feat = np.vstack([feat_train, feat_test])
    all_feat_sc = scaler.transform(all_feat)
    all_labels  = np.concatenate([y_train, y_test])
    all_subj    = np.concatenate([s_train, s_test])

    for sid in tqdm(unique_subjects, desc="Subject-wise"):
        mask = (all_subj == sid)
        Xs   = all_feat_sc[mask]
        ys   = all_labels[mask]
        if len(np.unique(ys)) < 2 or len(ys) < 4:
            continue
        try:
            Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(
                Xs, ys, test_size=0.3, random_state=SEED, stratify=ys)
            best_acc_subj = 0
            for cname, (c, pg) in classifiers.items():
                c.fit(Xs_tr, ys_tr)
                a = accuracy_score(ys_te, c.predict(Xs_te))
                if a > best_acc_subj:
                    best_acc_subj = a
            subject_accs[sid] = best_acc_subj
        except Exception:
            subject_accs[sid] = 0.0

    if subject_accs:
        avg_subj = np.mean(list(subject_accs.values()))
        print(f"  Average subject-wise accuracy: {avg_subj*100:.3f}%")
        plot_subject_wise(subject_accs, dataset_name, out_dir)
        with open(os.path.join(out_dir, 'subject_accs.json'), 'w') as f:
            json.dump({str(k): float(v) for k, v in subject_accs.items()}, f, indent=2)

    # ── 11. t-SNE ──
    if not args.skip_tsne:
        plot_tsne(feat_test_sc, y_test, y_pred_best, dataset_name, out_dir)

    print(f"\n  Outputs saved to: {out_dir}")
    return results_df


# ─────────────────────────────────────────────
# SINGLE IMAGE VERIFICATION
# ─────────────────────────────────────────────

def verify_single_image(image_path, dataset_name):
    """Verify a single signature image against a trained model."""
    out_dir  = os.path.join(BASE_OUT, dataset_name)
    feat_ext_path = os.path.join(out_dir, 'vgg19_finetuned.h5')
    scaler_path   = os.path.join(out_dir, 'scaler.pkl')

    if not os.path.exists(feat_ext_path):
        print(f"[ERROR] No trained model found for {dataset_name}. Train first.")
        sys.exit(1)

    # Load scaler
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)

    # Rebuild & load feature extractor
    _, feat_extractor = build_vgg19_extractor(out_dir, dataset_name)
    ft_model, _ = build_vgg19_extractor(out_dir, dataset_name)
    ft_model.load_weights(feat_ext_path)
    for layer in feat_extractor.layers:
        try:
            feat_extractor.get_layer(layer.name).set_weights(
                ft_model.get_layer(layer.name).get_weights())
        except Exception:
            pass

    # Load best classifier
    clf_files = sorted(glob(os.path.join(out_dir, 'clf_*.pkl')))
    best_acc  = 0
    best_clf  = None

    results_csv = os.path.join(out_dir, f'results_{dataset_name}.csv')
    if os.path.exists(results_csv):
        df = pd.read_csv(results_csv)
        best_name = df.sort_values('Accuracy', ascending=False).iloc[0]['Classifier']
        clf_file  = os.path.join(out_dir, f'clf_{best_name.replace(" ","_")}.pkl')
        if os.path.exists(clf_file):
            with open(clf_file, 'rb') as f:
                best_clf = pickle.load(f)
    else:
        for cpath in clf_files:
            with open(cpath, 'rb') as f:
                best_clf = pickle.load(f)
            break

    if best_clf is None:
        print("[ERROR] No trained classifier found. Train first.")
        sys.exit(1)

    # Preprocess and extract features
    img_arr = preprocess_image(image_path)
    img_arr = np.expand_dims(img_arr, axis=0)
    feat    = feat_extractor.predict(img_arr, verbose=0)
    feat_sc = scaler.transform(feat)

    pred = best_clf.predict(feat_sc)[0]
    if hasattr(best_clf, 'predict_proba'):
        proba = best_clf.predict_proba(feat_sc)[0]
        conf  = proba[pred]
    else:
        conf = 0.0

    result = "GENUINE" if pred == 1 else "FORGED"
    print(f"\n{'='*40}")
    print(f"  Image: {image_path}")
    print(f"  Dataset model: {dataset_name}")
    print(f"  Prediction: {result}")
    if conf > 0:
        print(f"  Confidence: {conf*100:.2f}%")
    print(f"{'='*40}\n")
    return result


# ─────────────────────────────────────────────
# ARGUMENT PARSER
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='SignaLearn - Signature Verification')
    p.add_argument('--mode', choices=['train', 'test', 'verify'],
                   default='train', help='Run mode')
    p.add_argument('--dataset', choices=['BHSig260_Bengali', 'CEDAR', 'UTSig', 'all'],
                   default='all', help='Dataset to use')
    p.add_argument('--image',   type=str,  default=None,
                   help='Path to single image for verify mode')
    p.add_argument('--retrain_vgg',  action='store_true',
                   help='Force retrain VGG19 even if checkpoint exists')
    p.add_argument('--retrain_clf',  action='store_true',
                   help='Force retrain classifiers even if cached')
    p.add_argument('--force_reload', action='store_true',
                   help='Force reload images (ignore numpy cache)')
    p.add_argument('--skip_tsne',    action='store_true',
                   help='Skip t-SNE computation (saves time)')
    return p.parse_args()


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

LOADERS = {
    "BHSig260_Bengali": (load_bhsig260, DATASET_PATHS["BHSig260_Bengali"]),
    "CEDAR":            (load_cedar,    DATASET_PATHS["CEDAR"]),
    "UTSig":            (load_utsig,    DATASET_PATHS["UTSig"]),
}

if __name__ == '__main__':
    args = parse_args()
    os.makedirs(BASE_OUT, exist_ok=True)

    if args.mode == 'verify':
        if args.image is None:
            print("[ERROR] --image required for verify mode")
            sys.exit(1)
        ds = args.dataset if args.dataset != 'all' else 'CEDAR'
        verify_single_image(args.image, ds)

    elif args.mode in ('train', 'test'):
        datasets_to_run = (
            list(LOADERS.keys()) if args.dataset == 'all'
            else [args.dataset]
        )
        all_results = {}
        for ds_name in datasets_to_run:
            loader_fn, data_root = LOADERS[ds_name]
            if not os.path.isdir(data_root):
                print(f"[WARN] Data path not found: {data_root}. Skipping.")
                continue
            res = run_dataset(ds_name, loader_fn, data_root, args)
            if res is not None and not res.empty:
                all_results[ds_name] = res
            else:
                print(f"  [SKIP] {ds_name} had no valid results.")

        print("\n\n" + "="*60)
        print("  FINAL SUMMARY")
        print("="*60)
        for ds_name, df in all_results.items():
            best = df.sort_values('Accuracy', ascending=False).iloc[0]
            print(f"  {ds_name}: Best={best['Classifier']} ({best['Accuracy']:.3f}%)")
