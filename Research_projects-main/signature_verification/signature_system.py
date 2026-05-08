"""
=============================================================================
COMPLETE OFFLINE SIGNATURE VERIFICATION SYSTEM  — LINUX VERSION
Combining: SignGuard (GWO + CS-LBP + OC-CSLBP) + VGG19 Transfer Learning
Datasets  : CEDAR, BHSig260 (Bengali + Hindi), UTSig
Path      : /home/projectwork/Desktop/Data/
=============================================================================
HOW TO USE:
  python3 signature_system.py --mode train
  python3 signature_system.py --mode test_image --image "/path/to/image.tif"
  python3 signature_system.py --mode tune
  python3 signature_system.py --mode evaluate
=============================================================================
"""

import os
import sys
import argparse
import warnings
import pickle
import json
import time
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib
matplotlib.use('Agg')          # non-interactive backend for Linux servers
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import scipy.ndimage as ndimage
from scipy.stats import pearsonr

import tensorflow as tf
from tensorflow.keras.applications import VGG19
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint,
                                        ReduceLROnPlateau, CSVLogger)
from tensorflow.keras.optimizers import Adam

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (train_test_split, cross_val_score)
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.decomposition import PCA
import xgboost as xgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ─────────────────────────────────────────────────────────────────────────
# GLOBAL PATHS  — Linux
# ─────────────────────────────────────────────────────────────────────────
DESKTOP_DIR     = "/home/projectwork/Desktop"
BASE_DIR        = os.path.join(DESKTOP_DIR, "Data")
CEDAR_DIR       = os.path.join(BASE_DIR, "CEDAR")
BHSIG_DIR       = os.path.join(BASE_DIR, "BHSig260")
UTSIG_DIR       = os.path.join(BASE_DIR, "UTSig")

# All outputs go to Desktop/signature_results/
SAVE_DIR        = os.path.join(DESKTOP_DIR, "signature_results")
CHECKPOINT_DIR  = os.path.join(SAVE_DIR, "checkpoints")
LOG_DIR         = os.path.join(SAVE_DIR, "logs")
RESULTS_DIR     = os.path.join(SAVE_DIR, "results")
FEATURE_DIR     = os.path.join(SAVE_DIR, "features")

for d in [SAVE_DIR, CHECKPOINT_DIR, LOG_DIR, RESULTS_DIR, FEATURE_DIR]:
    os.makedirs(d, exist_ok=True)

FEATURE_CACHE       = os.path.join(FEATURE_DIR, "feature_cache.pkl")
TRAIN_FEATURE_PATH  = os.path.join(FEATURE_DIR, "train_features.pkl")
TEST_FEATURE_PATH   = os.path.join(FEATURE_DIR, "test_features.pkl")
CLASSIFIER_SAVE     = os.path.join(SAVE_DIR, "best_classifier.pkl")
SCALER_SAVE         = os.path.join(SAVE_DIR, "scaler.pkl")
PCA_SAVE            = os.path.join(SAVE_DIR, "pca.pkl")
VGG_CKPT            = os.path.join(CHECKPOINT_DIR, "vgg19_best.h5")
VGG_FEATURE_MODEL   = os.path.join(SAVE_DIR, "vgg19_feature_model.h5")
HISTORY_CSV         = os.path.join(LOG_DIR, "vgg19_history.csv")
HYPERPARAM_JSON     = os.path.join(SAVE_DIR, "best_hyperparams.json")
SPLIT_SAVE          = os.path.join(SAVE_DIR, "data_split.pkl")

# ─────────────────────────────────────────────────────────────────────────
# LOGGER
# ─────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "training.log")),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 1 — GWO (Gray Wolf Optimization) PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════
class GrayWolfOptimizer:
    """
    GWO as in SignGuard paper.
    Optimises a binarisation threshold using wolf hierarchy.
    Fitness = sum of Canny edge pixels.
    """

    def __init__(self, pop_size=8, max_iter=15,
                 alpha_fact=0.6, beta_fact=0.75):
        self.pop_size   = pop_size
        self.max_iter   = max_iter
        self.alpha_fact = alpha_fact
        self.beta_fact  = beta_fact

    def _fitness(self, image, threshold):
        low   = max(0,   int(threshold * 255) - 30)
        high  = min(255, int(threshold * 255) + 30)
        edges = cv2.Canny(image, low, high)
        return float(np.sum(edges))

    def optimize(self, image_gray):
        dim = 1
        Os  = np.random.uniform(0, 1, (self.pop_size, dim))

        alpha_Os = np.array([self.alpha_fact])
        beta_Os  = np.array([self.beta_fact])
        delta_Os = np.random.uniform(0, 1, dim)

        for _ in range(self.max_iter):
            fitness    = [self._fitness(image_gray, float(Os[i, 0]))
                          for i in range(self.pop_size)]
            sorted_idx = np.argsort(fitness)[::-1]

            alpha_Os = Os[sorted_idx[0]].copy()
            beta_Os  = Os[sorted_idx[1]].copy() if self.pop_size > 1 else alpha_Os.copy()
            delta_Os = Os[sorted_idx[2]].copy() if self.pop_size > 2 else beta_Os.copy()

            A        = 2.0 * alpha_Os * np.random.rand(dim) - alpha_Os
            ud_alpha = 2.0 * alpha_Os * np.random.rand(dim) - alpha_Os
            ud_beta  = 2.0 * beta_Os  * np.random.rand(dim) - beta_Os

            for i in range(self.pop_size):
                itr_alpha = np.abs(ud_alpha * alpha_Os - Os[i])
                itr_beta  = np.abs(ud_beta  * beta_Os  - Os[i])
                itr_delta = np.abs(alpha_Os - Os[i])
                fin_Os    = ((alpha_Os - A * itr_alpha) +
                             (beta_Os  - A * itr_beta)  +
                             (delta_Os - A * itr_delta)) / 3.0
                Os[i]     = np.clip(fin_Os, 0, 1)

        best = float(np.clip(
            (alpha_Os[0] + beta_Os[0] + delta_Os[0]) / 3.0, 0.05, 0.95))
        return best

    def create_binary_map(self, image_gray):
        threshold = self.optimize(image_gray)
        pval      = int(threshold * 255)
        _, binary = cv2.threshold(image_gray, pval, 255, cv2.THRESH_BINARY)
        return binary, threshold


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 2 — CS-LBP & OC-CSLBP TEXTURE FEATURES
# ═══════════════════════════════════════════════════════════════════════════
class TextureFeatureExtractor:
    """
    CS-LBP  (Eq.9-10 of SignGuard)
    OC-CSLBP (Algorithm 1 of SignGuard)

    FIX: _get_offsets() corrected — cos for x-axis, sin for y-axis
         (standard image coordinate convention)
    """

    def __init__(self, radius=1, n_points=8, threshold=0.1):
        self.R = radius
        self.N = n_points
        self.T = threshold

    def _get_offsets(self):
        # FIX: was (sin, cos) → corrected to (cos, sin) for proper
        #      circular neighbor ordering in image (row, col) coordinates
        angles = [2 * np.pi * i / self.N for i in range(self.N)]
        return [(int(round(self.R * np.cos(a))),
                 int(round(self.R * np.sin(a)))) for a in angles]

    def compute_cslbp(self, image):
        h, w    = image.shape
        n_half  = self.N // 2
        n_bins  = 2 ** n_half
        hist    = np.zeros(n_bins, dtype=np.float64)
        offsets = self._get_offsets()
        pad     = self.R
        img_pad = np.pad(image.astype(np.float64), pad, mode='reflect')

        for y in range(pad, h + pad):
            for x in range(pad, w + pad):
                code = 0
                for i in range(n_half):
                    dy0, dx0 = offsets[i]
                    dy1, dx1 = offsets[i + n_half]
                    diff     = (img_pad[y + dy0, x + dx0]
                                - img_pad[y + dy1, x + dx1])
                    if diff > self.T:
                        code += 2 ** i
                hist[code] += 1

        s = hist.sum()
        if s > 0:
            hist /= s
        return hist

    def compute_oc_cslbp(self, image):
        h, w    = image.shape
        hist1   = np.zeros(4, dtype=np.float64)
        hist2   = np.zeros(4, dtype=np.float64)
        offsets = self._get_offsets()
        pad     = self.R
        img_pad = np.pad(image.astype(np.float64), pad, mode='reflect')

        for y in range(pad, h + pad):
            for x in range(pad, w + pad):
                nb = [img_pad[y + dy, x + dx] for dy, dx in offsets]
                a  = 1 if (nb[0] - nb[4]) > self.T else 0
                b  = 1 if (nb[2] - nb[6]) > self.T else 0
                hist1[a + b * 2] += 1
                c  = 1 if (nb[1] - nb[5]) > self.T else 0
                d  = 1 if (nb[3] - nb[7]) > self.T else 0
                hist2[c + d * 2] += 1

        total = h * w
        if total > 0:
            hist1 /= total
            hist2 /= total
        return np.concatenate([hist1, hist2])

    def compute_block_features(self, image, n_blocks=4):
        h, w     = image.shape
        bh       = max(1, h // n_blocks)
        bw       = max(1, w // n_blocks)
        features = []
        for i in range(n_blocks):
            for j in range(n_blocks):
                block = image[i * bh:(i + 1) * bh,
                              j * bw:(j + 1) * bw]
                if block.size == 0:
                    continue
                features.append(np.concatenate([
                    self.compute_cslbp(block),
                    self.compute_oc_cslbp(block)
                ]))
        return (np.concatenate(features)
                if features else np.zeros(384, dtype=np.float64))


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 3 — PRINCIPAL ORIENTATION ALIGNMENT (POA)
# ═══════════════════════════════════════════════════════════════════════════
class POA:
    def align(self, image_binary):
        try:
            coords = np.column_stack(np.where(image_binary > 0))
            if len(coords) < 10:
                return image_binary
            mean   = coords.mean(axis=0)
            cov    = np.cov((coords - mean).T)
            evals, evecs = np.linalg.eigh(cov)
            dominant     = evecs[:, np.argmax(evals)]
            angle        = np.degrees(np.arctan2(dominant[0], dominant[1]))
            if abs(angle) > 45:
                angle -= 90 if angle > 0 else -90
            h, w    = image_binary.shape
            M       = cv2.getRotationMatrix2D((w // 2, h // 2), -angle, 1.0)
            aligned = cv2.warpAffine(image_binary, M, (w, h),
                                     flags=cv2.INTER_NEAREST,
                                     borderValue=0)
            return aligned
        except Exception:
            return image_binary


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 4 — GEOMETRIC FEATURES
# ═══════════════════════════════════════════════════════════════════════════
def extract_geometric_features(image_binary):
    h, w   = image_binary.shape
    total  = h * w
    coords = np.column_stack(np.where(image_binary > 0))
    if len(coords) == 0:
        return np.zeros(14, dtype=np.float32)

    ymin, xmin = coords.min(axis=0)
    ymax, xmax = coords.max(axis=0)
    bb_h  = max(ymax - ymin, 1)
    bb_w  = max(xmax - xmin, 1)
    cy    = coords[:, 0].mean() / h
    cx    = coords[:, 1].mean() / w
    inked = np.sum(image_binary > 0)

    h_proj = (image_binary > 0).sum(axis=1).astype(float) / w
    v_proj = (image_binary > 0).sum(axis=0).astype(float) / h

    return np.array([
        bb_w / max(bb_h, 1),
        cx, cy,
        inked / total,
        bb_h / h, bb_w / w,
        h_proj.mean(), h_proj.std(),
        v_proj.mean(), v_proj.std(),
        float(np.percentile(h_proj, 25)),
        float(np.percentile(h_proj, 75)),
        float(np.percentile(v_proj, 25)),
        float(np.percentile(v_proj, 75)),
    ], dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 5 — VGG19 FEATURE EXTRACTOR
# ═══════════════════════════════════════════════════════════════════════════
class VGG19FeatureExtractor:
    def __init__(self, input_shape=(224, 224, 3), feature_dim=256):
        self.input_shape   = input_shape
        self.feature_dim   = feature_dim
        self.full_model    = None
        self.feature_model = None
        self._build_model()

    def _build_model(self):
        base = VGG19(weights='imagenet',
                     include_top=False,
                     input_shape=self.input_shape)
        for layer in base.layers[:15]:
            layer.trainable = False
        for layer in base.layers[15:]:
            layer.trainable = True

        x   = GlobalAveragePooling2D()(base.output)
        x   = Dense(512, activation='relu', name='dense_512')(x)
        x   = Dropout(0.4)(x)
        x   = Dense(self.feature_dim, activation='relu',
                    name='feature_layer')(x)
        out = Dense(2, activation='softmax', name='output')(x)

        self.full_model    = Model(inputs=base.input, outputs=out,
                                   name='VGG19_Signature')
        self.feature_model = Model(
            inputs=base.input,
            outputs=self.full_model.get_layer('feature_layer').output,
            name='VGG19_Feature_Extractor')

    def compile(self, lr=5e-5):
        self.full_model.compile(
            optimizer=Adam(learning_rate=lr),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy'])

    def preprocess_image(self, image_path):
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read: {image_path}")
        img  = cv2.resize(img, (224, 224))
        img  = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img  = img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return (img - mean) / std

    def extract(self, image_path):
        img = self.preprocess_image(image_path)
        img = np.expand_dims(img, axis=0)
        return self.feature_model.predict(img, verbose=0)[0]


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 6 — FULL FEATURE PIPELINE
# ═══════════════════════════════════════════════════════════════════════════
class FullFeaturePipeline:
    def __init__(self, vgg_extractor=None, img_size=512):
        self.gwo      = GrayWolfOptimizer(pop_size=8, max_iter=15)
        self.texture  = TextureFeatureExtractor(radius=1, n_points=8,
                                                threshold=0.1)
        self.poa      = POA()
        self.vgg      = vgg_extractor
        self.img_size = img_size

    def preprocess_for_handcrafted(self, image_path):
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read: {image_path}")
        img       = cv2.resize(img, (self.img_size, self.img_size))
        binary, _ = self.gwo.create_binary_map(img)
        aligned   = self.poa.align(binary)
        return aligned, img

    def extract(self, image_path):
        aligned, _   = self.preprocess_for_handcrafted(image_path)
        texture_feat = self.texture.compute_block_features(aligned, n_blocks=4)
        geo_feat     = extract_geometric_features(aligned)
        vgg_feat     = (self.vgg.extract(image_path)
                        if self.vgg is not None else np.array([]))
        return np.concatenate([texture_feat, geo_feat, vgg_feat])


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 7 — DATASET LOADERS
# ═══════════════════════════════════════════════════════════════════════════
def load_cedar(cedar_dir):
    """
    CEDAR/
      1/  2/  3/ ...  (person folders)
        original_1_1.png   → genuine (1)
        forgeries_1_1.png  → forged  (0)
    """
    samples    = []
    extensions = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')

    if not os.path.exists(cedar_dir):
        log.warning(f"CEDAR folder not found: {cedar_dir}")
        return samples

    for person_folder in sorted(os.listdir(cedar_dir)):
        person_path = os.path.join(cedar_dir, person_folder)
        if not os.path.isdir(person_path):
            continue
        for filename in os.listdir(person_path):
            if not filename.lower().endswith(extensions):
                continue
            filepath   = os.path.join(person_path, filename)
            name_lower = filename.lower()
            if name_lower.startswith('original'):
                samples.append((filepath, 1))
            elif name_lower.startswith('forgeries'):
                samples.append((filepath, 0))

    log.info(f"CEDAR loaded: "
             f"{sum(1 for _, l in samples if l == 1)} genuine, "
             f"{sum(1 for _, l in samples if l == 0)} forged")
    return samples


def load_bhsig260(bhsig_dir):
    """
    BHSig260/
      BHSig260-Bengali/
        BHSig260-Bengali/
          1/  2/ ...
            B-S-1-G-01.tif  → genuine (1)   [-G-]
            B-S-1-F-01.tif  → forged  (0)   [-F-]
            B-S-1 F-01.tif  → forged  (0)   [space variant]
      BHSig260-Hindi/
        BHSig260-Hindi/
          1/  2/ ...
    """
    samples    = []
    extensions = ('.tif', '.tiff', '.png', '.jpg', '.bmp')

    script_configs = [
        ("BHSig260-Bengali", "BHSig260-Bengali"),
        ("BHSig260-Hindi",   "BHSig260-Hindi"),
    ]

    for outer, inner in script_configs:
        inner_dir = os.path.join(bhsig_dir, outer, inner)
        if not os.path.exists(inner_dir):
            log.warning(f"BHSig260 folder not found: {inner_dir}")
            continue

        for person_folder in sorted(os.listdir(inner_dir)):
            person_path = os.path.join(inner_dir, person_folder)
            if not os.path.isdir(person_path):
                continue
            for filename in os.listdir(person_path):
                if not filename.lower().endswith(extensions):
                    continue
                filepath = os.path.join(person_path, filename)
                # Normalise spaces → hyphens, uppercase
                name_up  = (os.path.splitext(filename)[0]
                            .upper().replace(' ', '-'))
                if '-G-' in name_up:
                    samples.append((filepath, 1))
                elif '-F-' in name_up:
                    samples.append((filepath, 0))

    log.info(f"BHSig260 loaded: "
             f"{sum(1 for _, l in samples if l == 1)} genuine, "
             f"{sum(1 for _, l in samples if l == 0)} forged")
    return samples


def load_utsig(utsig_dir):
    """
    UTSig/
      Genuine/
        1/  2/  3/ ...   all images inside = genuine (1)
      Forgery/
        Opposite Hand/
          1/  2/ ...     all images inside = forged  (0)
        Simple/
          1/  2/ ...     forged (0)
        Skilled/
          1/  2/ ...     forged (0)
    Image names are just numbers: 1.tif, 2.tif, 11.tif etc.
    """
    samples    = []
    extensions = ('.tif', '.tiff', '.png', '.jpg', '.bmp')

    if not os.path.exists(utsig_dir):
        log.warning(f"UTSig folder not found: {utsig_dir}")
        return samples

    # ── Genuine ──────────────────────────────────────────────────────────
    genuine_dir = os.path.join(utsig_dir, "Genuine")
    if os.path.exists(genuine_dir):
        for person_folder in sorted(os.listdir(genuine_dir)):
            person_path = os.path.join(genuine_dir, person_folder)
            if not os.path.isdir(person_path):
                continue
            for filename in sorted(os.listdir(person_path)):
                if filename.lower().endswith(extensions):
                    samples.append(
                        (os.path.join(person_path, filename), 1))
    else:
        log.warning(f"UTSig Genuine folder not found: {genuine_dir}")

    # ── Forgery (all sub-types, all sub-folders, recursively) ────────────
    forgery_dir = os.path.join(utsig_dir, "Forgery")
    if os.path.exists(forgery_dir):
        for root, dirs, files in os.walk(forgery_dir):
            dirs.sort()
            for filename in sorted(files):
                if filename.lower().endswith(extensions):
                    samples.append(
                        (os.path.join(root, filename), 0))
    else:
        log.warning(f"UTSig Forgery folder not found: {forgery_dir}")

    log.info(f"UTSig loaded: "
             f"{sum(1 for _, l in samples if l == 1)} genuine, "
             f"{sum(1 for _, l in samples if l == 0)} forged")
    return samples


def load_all_datasets():
    all_samples  = []
    all_samples += load_cedar(CEDAR_DIR)
    all_samples += load_bhsig260(BHSIG_DIR)
    all_samples += load_utsig(UTSIG_DIR)

    if not all_samples:
        raise RuntimeError(
            "No samples found!  Check paths:\n"
            f"  CEDAR  → {CEDAR_DIR}\n"
            f"  BHSig  → {BHSIG_DIR}\n"
            f"  UTSig  → {UTSIG_DIR}\n")

    log.info(f"Total: {len(all_samples)} samples  "
             f"(genuine={sum(1 for _, l in all_samples if l == 1)}, "
             f"forged={sum(1 for _, l in all_samples if l == 0)})")
    return all_samples


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 8 — PERSISTENT TRAIN / TEST SPLIT
# ═══════════════════════════════════════════════════════════════════════════
def get_or_create_split(all_samples):
    """
    Creates 80/20 split once, saves it, and reloads on future runs.
    Guarantees the same test set across all experiments.
    """
    if os.path.exists(SPLIT_SAVE):
        log.info("Loading saved data split …")
        with open(SPLIT_SAVE, 'rb') as f:
            split = pickle.load(f)
        log.info(f"  Train={len(split['train'])}, "
                 f"Test={len(split['test'])}")
        return split['train'], split['test']

    labels = [s[1] for s in all_samples]
    train_s, test_s = train_test_split(
        all_samples, test_size=0.20,
        stratify=labels, random_state=42)

    with open(SPLIT_SAVE, 'wb') as f:
        pickle.dump({'train': train_s, 'test': test_s}, f)
    log.info(f"Split created and saved:  "
             f"Train={len(train_s)}, Test={len(test_s)}")
    return train_s, test_s


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 9 — FEATURE CACHE  (crash-safe, resumable extraction)
# ═══════════════════════════════════════════════════════════════════════════
def load_or_extract_features(samples, pipeline,
                             save_path, cache_path=FEATURE_CACHE):
    """
    If save_path exists → load the complete numpy arrays.
    Otherwise extract feature-by-feature, caching every 50 new images,
    so an interrupted run can resume without re-doing completed images.
    """
    if os.path.exists(save_path):
        log.info(f"Loading saved features: {save_path}")
        with open(save_path, 'rb') as f:
            data = pickle.load(f)
        return data['X'], data['y']

    # Per-image cache (for resuming mid-extraction)
    cached = {}
    if os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            cached = pickle.load(f)
        log.info(f"Loaded {len(cached)} cached image features.")

    features, labels = [], []
    new_count = 0

    for path, label in tqdm(samples, desc="Extracting features", unit="img"):
        key = str(path)
        if key in cached:
            feat = cached[key]
        else:
            try:
                feat          = pipeline.extract(path)
                cached[key]   = feat
                new_count    += 1
                if new_count % 50 == 0:     # flush every 50 new images
                    with open(cache_path, 'wb') as f:
                        pickle.dump(cached, f)
            except Exception as e:
                log.warning(f"Skipping {path}: {e}")
                continue

        features.append(feat)
        labels.append(label)

    # Final flush
    with open(cache_path, 'wb') as f:
        pickle.dump(cached, f)

    X = np.array(features, dtype=np.float32)
    y = np.array(labels,   dtype=np.int32)

    with open(save_path, 'wb') as f:
        pickle.dump({'X': X, 'y': y}, f)
    log.info(f"Features saved → {save_path}  shape={X.shape}")
    return X, y


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 10 — VGG19 FINE-TUNING TRAINER
# ═══════════════════════════════════════════════════════════════════════════
class VGG19Trainer:

    def __init__(self, extractor: VGG19FeatureExtractor):
        self.extractor = extractor

    def _py_load(self, path_bytes):
        # FIX: wrapped in try/except so a bad image inside tf.py_function
        #      returns a zero tensor instead of crashing the dataset pipeline
        try:
            return self.extractor.preprocess_image(
                path_bytes.decode('utf-8'))
        except Exception:
            return np.zeros((224, 224, 3), dtype=np.float32)

    def prepare_dataset(self, samples, batch_size=32):
        paths  = [s[0] for s in samples]
        labels = [s[1] for s in samples]

        def load_fn(path, label):
            img = tf.py_function(
                func=self._py_load, inp=[path], Tout=tf.float32)
            img.set_shape([224, 224, 3])
            return img, label

        ds = tf.data.Dataset.from_tensor_slices(
            (tf.constant(paths,  dtype=tf.string),
             tf.constant(labels, dtype=tf.int32)))
        ds = (ds.shuffle(len(samples), seed=42)
                .map(load_fn, num_parallel_calls=tf.data.AUTOTUNE)
                .batch(batch_size)
                .prefetch(tf.data.AUTOTUNE))
        return ds

    def train(self, train_samples, val_samples,
              epochs=50, batch_size=32, lr=5e-5, patience=7):

        if os.path.exists(VGG_CKPT):
            log.info(f"Resuming VGG19 from checkpoint: {VGG_CKPT}")
            self.extractor.full_model.load_weights(VGG_CKPT)

        self.extractor.compile(lr=lr)
        train_ds = self.prepare_dataset(train_samples, batch_size)
        val_ds   = self.prepare_dataset(val_samples,   batch_size)

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=patience,
                          restore_best_weights=True, verbose=1,
                          min_delta=1e-4),
            ModelCheckpoint(VGG_CKPT, monitor='val_accuracy',
                            save_best_only=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                              patience=3, min_lr=1e-7, verbose=1),
            CSVLogger(HISTORY_CSV, append=True),
        ]

        log.info("Fine-tuning VGG19 …")
        history = self.extractor.full_model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1)
        return history

    def plot_history(self):
        if not os.path.exists(HISTORY_CSV):
            return
        df  = pd.read_csv(HISTORY_CSV)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(df['accuracy'],     label='train')
        axes[0].plot(df['val_accuracy'], label='val')
        axes[0].set_title('VGG19 Accuracy')
        axes[0].legend()
        axes[1].plot(df['loss'],     label='train')
        axes[1].plot(df['val_loss'], label='val')
        axes[1].set_title('VGG19 Loss')
        axes[1].legend()
        plt.tight_layout()
        out = os.path.join(RESULTS_DIR, "vgg19_history.png")
        plt.savefig(out, dpi=150)
        plt.close()
        log.info(f"VGG19 history plot: {out}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 11 — ML CLASSIFIER SUITE
# ═══════════════════════════════════════════════════════════════════════════
class MLClassifierSuite:

    def __init__(self, use_pca=True, pca_variance=0.95):
        self.scaler     = StandardScaler()
        self.pca        = (PCA(n_components=pca_variance, svd_solver='full')
                           if use_pca else None)
        self.best_model = None
        self.best_name  = ""
        self.best_score = 0.0

    def get_classifiers(self):
        return {
            "SVM_RBF": SVC(kernel='rbf', probability=True,
                           C=10, gamma='scale', random_state=42),
            "SVM_Linear": SVC(kernel='linear', probability=True,
                              C=1, random_state=42),
            "RandomForest": RandomForestClassifier(
                n_estimators=200, max_depth=30,
                min_samples_leaf=1, min_samples_split=2,
                random_state=42, n_jobs=-1),
            "XGBoost": xgb.XGBClassifier(
                n_estimators=300, max_depth=5,
                learning_rate=0.01,
                eval_metric='logloss', random_state=42,
                tree_method='hist', n_jobs=-1),
            "GradientBoosting": GradientBoostingClassifier(
                n_estimators=200, max_depth=5,
                learning_rate=0.05, random_state=42),
        }

    def fit_transform(self, X_train, X_test):
        X_tr = self.scaler.fit_transform(X_train)
        X_te = self.scaler.transform(X_test)
        if self.pca:
            X_tr = self.pca.fit_transform(X_tr)
            X_te = self.pca.transform(X_te)
            log.info(f"PCA: {X_tr.shape[1]} components  "
                     f"({self.pca.explained_variance_ratio_.sum()*100:.1f}% "
                     f"variance)")
        return X_tr, X_te

    def transform_only(self, X):
        x = self.scaler.transform(X)
        if self.pca:
            x = self.pca.transform(x)
        return x

    def train_and_evaluate(self, X_train, y_train, X_test, y_test):
        X_tr, X_te = self.fit_transform(X_train, X_test)
        results    = {}

        for name, clf in self.get_classifiers().items():
            log.info(f"Training {name} …")
            t0     = time.time()
            cv_sc  = cross_val_score(clf, X_tr, y_train,
                                     cv=5, scoring='accuracy', n_jobs=-1)
            clf.fit(X_tr, y_train)
            y_pred = clf.predict(X_te)
            y_prob = clf.predict_proba(X_te)[:, 1]
            acc    = accuracy_score(y_test, y_pred) * 100
            auc    = roc_auc_score(y_test, y_prob) * 100
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            far    = fp / (fp + tn) * 100 if (fp + tn) > 0 else 0.0
            frr    = fn / (fn + tp) * 100 if (fn + tp) > 0 else 0.0
            aer    = (far + frr) / 2
            el     = time.time() - t0

            results[name] = dict(acc=acc, auc=auc, far=far, frr=frr,
                                 aer=aer,
                                 cv_mean=cv_sc.mean() * 100,
                                 cv_std=cv_sc.std() * 100,
                                 time=el)
            log.info(f"  {name}: Acc={acc:.2f}% AUC={auc:.2f}% "
                     f"FAR={far:.2f}% FRR={frr:.2f}% AER={aer:.2f}% "
                     f"5-CV={cv_sc.mean()*100:.2f}±{cv_sc.std()*100:.2f}% "
                     f"[{el:.1f}s]")

            if acc > self.best_score:
                self.best_score = acc
                self.best_model = clf
                self.best_name  = name

        log.info(f"\n★  Best classifier: {self.best_name}  "
                 f"Accuracy = {self.best_score:.2f}%")
        self._save()
        self._plot(results)
        self._save_csv(results)
        return results

    def _save(self):
        with open(CLASSIFIER_SAVE, 'wb') as f:
            pickle.dump(self.best_model, f)
        with open(SCALER_SAVE, 'wb') as f:
            pickle.dump(self.scaler, f)
        if self.pca:
            with open(PCA_SAVE, 'wb') as f:
                pickle.dump(self.pca, f)
        log.info(f"Classifier saved: {CLASSIFIER_SAVE}")

    def load(self):
        if not os.path.exists(CLASSIFIER_SAVE):
            raise FileNotFoundError(
                f"No saved classifier at {CLASSIFIER_SAVE}\n"
                "Run training first:\n"
                "  python3 signature_system.py --mode train")
        with open(CLASSIFIER_SAVE, 'rb') as f:
            self.best_model = pickle.load(f)
        with open(SCALER_SAVE, 'rb') as f:
            self.scaler = pickle.load(f)
        if os.path.exists(PCA_SAVE):
            with open(PCA_SAVE, 'rb') as f:
                self.pca = pickle.load(f)
        log.info("Classifier loaded from disk.")

    def predict(self, features):
        x     = self.transform_only(features.reshape(1, -1))
        label = int(self.best_model.predict(x)[0])
        prob  = float(self.best_model.predict_proba(x)[0, label])
        return label, prob

    def _plot(self, results):
        names = list(results.keys())
        accs  = [results[n]['acc'] for n in names]
        fig, ax = plt.subplots(figsize=(10, 5))
        bars    = ax.barh(names, accs, color='steelblue')
        ax.set_xlabel('Accuracy (%)')
        ax.set_title('Classifier Comparison')
        ax.set_xlim(0, 110)
        for bar, val in zip(bars, accs):
            ax.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                    f'{val:.2f}%', va='center', fontsize=9)
        plt.tight_layout()
        out = os.path.join(RESULTS_DIR, 'classifier_comparison.png')
        plt.savefig(out, dpi=150)
        plt.close()
        log.info(f"Classifier comparison plot: {out}")

    def _save_csv(self, results):
        df  = pd.DataFrame(results).T
        out = os.path.join(RESULTS_DIR, 'classifier_results.csv')
        df.to_csv(out)
        log.info(f"Results CSV: {out}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 12 — OPTUNA HYPERPARAMETER TUNING
# ═══════════════════════════════════════════════════════════════════════════
def tune_hyperparameters(X_train, y_train, n_trials=60):
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X_train)

    def svm_obj(trial):
        C      = trial.suggest_float('C', 0.1, 100, log=True)
        gamma  = trial.suggest_categorical('gamma', ['scale', 'auto'])
        kernel = trial.suggest_categorical('kernel', ['rbf', 'linear'])
        clf    = SVC(C=C, gamma=gamma, kernel=kernel,
                     probability=True, random_state=42)
        return cross_val_score(clf, X_sc, y_train,
                               cv=5, scoring='accuracy').mean()

    log.info("Tuning SVM …")
    svm_study = optuna.create_study(direction='maximize')
    svm_study.optimize(svm_obj, n_trials=n_trials, show_progress_bar=True)
    log.info(f"Best SVM params : {svm_study.best_params}  "
             f"acc={svm_study.best_value * 100:.2f}%")

    def xgb_obj(trial):
        params = dict(
            n_estimators     = trial.suggest_int('n_est', 100, 500),
            max_depth        = trial.suggest_int('depth', 3, 10),
            learning_rate    = trial.suggest_float('lr', 0.005, 0.3, log=True),
            subsample        = trial.suggest_float('sub', 0.6, 1.0),
            colsample_bytree = trial.suggest_float('col', 0.6, 1.0),
            eval_metric='logloss', random_state=42,
            tree_method='hist', n_jobs=-1)
        clf = xgb.XGBClassifier(**params)
        return cross_val_score(clf, X_sc, y_train,
                               cv=5, scoring='accuracy').mean()

    log.info("Tuning XGBoost …")
    xgb_study = optuna.create_study(direction='maximize')
    xgb_study.optimize(xgb_obj, n_trials=n_trials, show_progress_bar=True)
    log.info(f"Best XGBoost params: {xgb_study.best_params}  "
             f"acc={xgb_study.best_value * 100:.2f}%")

    best = {'svm': svm_study.best_params,
            'xgb': xgb_study.best_params}
    with open(HYPERPARAM_JSON, 'w') as f:
        json.dump(best, f, indent=2)
    log.info(f"Hyperparameters saved: {HYPERPARAM_JSON}")
    return best


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 13 — HELPER PLOTS
# ═══════════════════════════════════════════════════════════════════════════
def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Forged', 'Genuine'],
                yticklabels=['Forged', 'Genuine'], ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title)
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR,
                       f"cm_{title.replace(' ', '_')}.png")
    plt.savefig(out, dpi=150)
    plt.close()
    log.info(f"Confusion matrix saved: {out}")


def plot_roc(y_true, y_prob, title="ROC Curve"):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc         = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f'AUC = {auc:.3f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR,
                       f"roc_{title.replace(' ', '_')}.png")
    plt.savefig(out, dpi=150)
    plt.close()
    log.info(f"ROC curve saved: {out}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 14 — TRAINING MODE
# ═══════════════════════════════════════════════════════════════════════════
def run_training():
    log.info("=" * 70)
    log.info("STARTING FULL TRAINING PIPELINE")
    log.info(f"Output folder → {SAVE_DIR}")
    log.info("=" * 70)

    # 1. Datasets + split
    all_samples              = load_all_datasets()
    train_samples, test_samples = get_or_create_split(all_samples)

    # 2. VGG19 fine-tuning
    vgg_extractor = VGG19FeatureExtractor()
    vgg_trainer   = VGG19Trainer(vgg_extractor)

    n_val = max(1, int(0.15 * len(train_samples)))
    vgg_trainer.train(
        train_samples[n_val:],
        train_samples[:n_val],
        epochs=50, batch_size=32, lr=5e-5, patience=7)
    vgg_trainer.plot_history()

    if os.path.exists(VGG_CKPT):
        vgg_extractor.full_model.load_weights(VGG_CKPT)

    vgg_extractor.feature_model.save(VGG_FEATURE_MODEL)
    log.info(f"VGG19 feature model saved: {VGG_FEATURE_MODEL}")

    # 3. Feature extraction (cached)
    pipeline = FullFeaturePipeline(vgg_extractor=vgg_extractor)

    log.info("Extracting TRAIN features …")
    X_train, y_train = load_or_extract_features(
        train_samples, pipeline, TRAIN_FEATURE_PATH)

    log.info("Extracting TEST features …")
    X_test, y_test = load_or_extract_features(
        test_samples, pipeline, TEST_FEATURE_PATH)

    log.info(f"Feature dimension: {X_train.shape[1]}")

    # 4. ML classifiers
    ml_suite = MLClassifierSuite(use_pca=True, pca_variance=0.95)
    ml_suite.train_and_evaluate(X_train, y_train, X_test, y_test)

    # 5. Final evaluation plots
    # FIX: was calling fit_transform() again here which re-fitted the scaler
    #      on test data — replaced with transform_only() which uses the
    #      already-fitted scaler/PCA from train_and_evaluate()
    x_te   = ml_suite.transform_only(X_test)
    y_pred = ml_suite.best_model.predict(x_te)
    y_prob = ml_suite.best_model.predict_proba(x_te)[:, 1]

    print("\n" + classification_report(
        y_test, y_pred, target_names=['Forged', 'Genuine']))
    plot_confusion_matrix(y_test, y_pred, "Best Classifier")
    plot_roc(y_test, y_prob, "Best Classifier ROC")

    log.info(f"\nAll done!  Results → {RESULTS_DIR}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 15 — TEST SINGLE IMAGE
# ═══════════════════════════════════════════════════════════════════════════
def test_single_image(image_path):
    image_path = str(image_path)
    if not os.path.exists(image_path):
        print(f"ERROR: Image not found: {image_path}")
        return

    log.info(f"Testing image: {image_path}")

    if not os.path.exists(VGG_FEATURE_MODEL):
        print(f"ERROR: VGG19 feature model not found at {VGG_FEATURE_MODEL}\n"
              "Run training first.")
        return

    vgg_extractor = VGG19FeatureExtractor()
    vgg_extractor.feature_model = tf.keras.models.load_model(
        VGG_FEATURE_MODEL)

    pipeline = FullFeaturePipeline(vgg_extractor=vgg_extractor)

    ml_suite = MLClassifierSuite(use_pca=True)
    ml_suite.load()

    try:
        features = pipeline.extract(image_path)
    except Exception as e:
        print(f"Feature extraction failed: {e}")
        return

    label, confidence = ml_suite.predict(features)
    result = "GENUINE" if label == 1 else "FORGED"
    symbol = "[GENUINE]" if label == 1 else "[FORGED]"

    print("\n" + "=" * 55)
    print(f"  Image      : {os.path.basename(image_path)}")
    print(f"  Prediction : {symbol}")
    print(f"  Confidence : {confidence * 100:.2f}%")
    print("=" * 55)

    # Visual: save GWO binary map alongside original
    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is not None:
        gwo            = GrayWolfOptimizer(pop_size=8, max_iter=15)
        resized        = cv2.resize(img_gray, (512, 512))
        binary, thresh = gwo.create_binary_map(resized)

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].imshow(resized, cmap='gray')
        axes[0].set_title("Original")
        axes[0].axis('off')
        axes[1].imshow(binary, cmap='gray')
        axes[1].set_title(
            f"GWO Binary Map  (thresh={thresh:.3f})\n"
            f"{symbol}  ({confidence * 100:.1f}%)")
        axes[1].axis('off')
        plt.tight_layout()
        out = os.path.join(RESULTS_DIR, "test_result.png")
        plt.savefig(out, dpi=150)
        plt.close()
        log.info(f"Visual result saved: {out}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 16 — EVALUATE MODE
# ═══════════════════════════════════════════════════════════════════════════
def run_evaluation():
    if not os.path.exists(TEST_FEATURE_PATH):
        print(f"Test features not found: {TEST_FEATURE_PATH}\n"
              "Run training first.")
        return

    with open(TEST_FEATURE_PATH, 'rb') as f:
        data = pickle.load(f)
    X_test = data['X']
    y_test = data['y']

    ml_suite = MLClassifierSuite(use_pca=True)
    ml_suite.load()

    x      = ml_suite.transform_only(X_test)
    y_pred = ml_suite.best_model.predict(x)
    y_prob = ml_suite.best_model.predict_proba(x)[:, 1]

    acc = accuracy_score(y_test, y_pred) * 100
    auc = roc_auc_score(y_test, y_prob) * 100
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    far = fp / (fp + tn) * 100 if (fp + tn) > 0 else 0.0
    frr = fn / (fn + tp) * 100 if (fn + tp) > 0 else 0.0

    print("\n" + "=" * 60)
    print("  FULL TEST-SET EVALUATION")
    print("=" * 60)
    print(f"  Accuracy : {acc:.2f}%")
    print(f"  AUC      : {auc:.2f}%")
    print(f"  FAR      : {far:.2f}%   (forged accepted as genuine)")
    print(f"  FRR      : {frr:.2f}%   (genuine rejected as forged)")
    print(f"  AER      : {(far + frr) / 2:.2f}%")
    print("=" * 60)
    print(classification_report(y_test, y_pred,
                                 target_names=['Forged', 'Genuine']))

    plot_confusion_matrix(y_test, y_pred, "Final Evaluation")
    plot_roc(y_test, y_prob, "Final Evaluation ROC")
    log.info(f"Evaluation plots saved: {RESULTS_DIR}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 17 — TUNE MODE
# ═══════════════════════════════════════════════════════════════════════════
def run_tuning():
    if not os.path.exists(TRAIN_FEATURE_PATH):
        print(f"Train features not found: {TRAIN_FEATURE_PATH}\n"
              "Run training first.")
        return

    with open(TRAIN_FEATURE_PATH, 'rb') as f:
        data = pickle.load(f)
    X_train = data['X']
    y_train = data['y']

    best_params = tune_hyperparameters(X_train, y_train, n_trials=60)
    print("\nBest hyperparameters found:")
    print(json.dumps(best_params, indent=2))
    print(f"\nSaved to: {HYPERPARAM_JSON}")


# ═══════════════════════════════════════════════════════════════════════════
# SECTION 18 — ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Offline Signature Verification System — Linux",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 signature_system.py --mode train\n"
            "  python3 signature_system.py --mode test_image "
            "--image /home/projectwork/Desktop/my_sig.tif\n"
            "  python3 signature_system.py --mode tune\n"
            "  python3 signature_system.py --mode evaluate\n"
        )
    )
    parser.add_argument(
        '--mode',
        choices=['train', 'test_image', 'tune', 'evaluate'],
        default='train',
        help='Which mode to run  (default: train)')
    parser.add_argument(
        '--image',
        type=str, default=None,
        help='Full path to a new signature image  '
             '(required for --mode test_image)')

    args = parser.parse_args()

    if args.mode == 'train':
        run_training()
    elif args.mode == 'test_image':
        if args.image is None:
            print("ERROR: --image is required with --mode test_image\n"
                  "Example:\n"
                  "  python3 signature_system.py --mode test_image "
                  "--image /home/projectwork/Desktop/my_sig.tif")
        else:
            test_single_image(args.image)
    elif args.mode == 'tune':
        run_tuning()
    elif args.mode == 'evaluate':
        run_evaluation()


if __name__ == "__main__":
    main()
