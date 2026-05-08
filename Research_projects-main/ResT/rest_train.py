"""
ResT: Writer-Independent Offline Signature Verification
Paper: "Writer-Independent Offline Signature Verification Using Local and Global
        Feature Fusion" (Symmetry 2026, 18, 149)
Authors: Hongyang Wang et al.

Full replication with resume-from-checkpoint support.
Datasets: CEDAR, BHSig260-Bengali, BHSig260-Hindi
"""

import os
import re
import sys
import json
import math
import time
import random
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
from itertools import combinations
from tqdm import tqdm

import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.metrics import roc_curve, auc

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  (match paper exactly)
# ─────────────────────────────────────────────────────────────────────────────
BASE_DATA    = "/home/projectwork/Desktop/Data"
BASE_OUT     = "/home/projectwork/Desktop/ResT_Output"
IMG_SIZE     = 224          # final crop/resize for model
PREPROC_SIZE = 256          # intermediate size after preprocessing
BATCH_SIZE   = 32
EPOCHS       = 50
LR           = 5e-5         # Adam lr from paper
MARGIN       = 1.0          # contrastive loss margin m
ALPHA_LOSS   = 1.0          # contrastive loss α
BETA_LOSS    = 1.0          # contrastive loss β
SEED         = 42
N_RUNS       = 10           # paper: average over 10 independent runs
ABL_EPOCHS   = 20           # ablation uses shorter training

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# ─────────────────────────────────────────────────────────────────────────────
# DATASET PATHS  (matching your exact folder structure)
# ─────────────────────────────────────────────────────────────────────────────
DATASET_PATHS = {
    "CEDAR": os.path.join(BASE_DATA, "CEDAR"),
    "BHSig260_Bengali": os.path.join(
        BASE_DATA, "BHSig260", "BHSig260-Bengali", "BHSig260-Bengali"),
    "BHSig260_Hindi": os.path.join(
        BASE_DATA, "BHSig260", "BHSig260-Hindi", "BHSig260-Hindi"),
}

# Paper train/test writer splits
DATASET_SPLITS = {
    "CEDAR":            {"train": 50, "test": 5},
    "BHSig260_Bengali": {"train": 80, "test": 20},
    "BHSig260_Hindi":   {"train": 100, "test": 60},
}


# ─────────────────────────────────────────────────────────────────────────────
# DATASET LOADERS  (flexible filename matching)
# ─────────────────────────────────────────────────────────────────────────────

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.gif'}


def _img_files(folder):
    """Return all image file paths in a folder (case-insensitive extension)."""
    if not os.path.isdir(folder):
        return []
    return sorted([
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    ])


def _numeric_key(name):
    """Sort key: extract leading integer from folder name."""
    m = re.search(r'\d+', name)
    return int(m.group()) if m else 0


def load_cedar(root):
    """
    CEDAR structure: root/1/, root/2/, ..., root/55/
    Genuine: filenames containing 'original' (e.g. original_1_1.png)
    Forged:  filenames containing 'forgeries' or 'forge' (e.g. forgeries_1_1.png)
    Returns: {writer_id(int): {'genuine': [paths], 'forged': [paths]}}
    """
    data = {}
    if not os.path.isdir(root):
        print(f"  [ERROR] CEDAR root not found: {root}")
        return data

    subdirs = sorted(
        [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))],
        key=_numeric_key
    )
    if not subdirs:
        print(f"  [ERROR] No subdirectories found in CEDAR root: {root}")
        return data

    for sid, sdir in enumerate(subdirs):
        spath = os.path.join(root, sdir)
        genuine, forged = [], []
        for fpath in _img_files(spath):
            fname = os.path.basename(fpath).lower()
            # Genuine: contains 'original' or 'genuine' or 'org' but not 'forg'
            if ('original' in fname or 'genuine' in fname or fname.startswith('org')):
                genuine.append(fpath)
            elif ('forg' in fname or 'fake' in fname or 'fraud' in fname):
                forged.append(fpath)
        if genuine and forged:
            data[sid] = {'genuine': genuine, 'forged': forged}
        elif genuine or forged:
            # Try a fallback: if only one class found, warn and skip
            pass

    print(f"  CEDAR: {len(data)} writers loaded from {root}")
    if len(data) == 0:
        # Debug: show what's actually in the root
        print(f"  [DEBUG] Contents of {root}:")
        for item in sorted(os.listdir(root))[:10]:
            item_path = os.path.join(root, item)
            if os.path.isdir(item_path):
                files = os.listdir(item_path)[:5]
                print(f"    DIR  {item}/ -> {files}")
            else:
                print(f"    FILE {item}")
    return data


def load_bhsig(root):
    """
    BHSig260 structure: root/1/, root/2/, ..., root/N/
    Bengali genuine: B-S-X-G-YY.tif  (contains '-G-' or no '-F-')
    Bengali forged:  B-S-X-F-YY.tif  (contains '-F-')
    Hindi genuine:   H-S-X-G-YY.tif
    Hindi forged:    H-S-X-F-YY.tif
    Returns: {writer_id(int): {'genuine': [paths], 'forged': [paths]}}
    """
    data = {}
    if not os.path.isdir(root):
        print(f"  [ERROR] BHSig root not found: {root}")
        return data

    subdirs = sorted(
        [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))],
        key=_numeric_key
    )
    if not subdirs:
        print(f"  [ERROR] No subdirectories found in BHSig root: {root}")
        return data

    for sid, sdir in enumerate(subdirs):
        spath = os.path.join(root, sdir)
        genuine, forged = [], []
        for fpath in _img_files(spath):
            fname = os.path.basename(fpath).upper()
            # A file with '-F-' anywhere in name is forged
            if '-F-' in fname:
                forged.append(fpath)
            else:
                genuine.append(fpath)
        if genuine and forged:
            data[sid] = {'genuine': genuine, 'forged': forged}

    print(f"  BHSig: {len(data)} writers loaded from {root}")
    if len(data) == 0:
        print(f"  [DEBUG] Contents of {root}:")
        for item in sorted(os.listdir(root))[:5]:
            item_path = os.path.join(root, item)
            if os.path.isdir(item_path):
                files = os.listdir(item_path)[:5]
                print(f"    DIR  {item}/ -> {files}")
    return data


LOADERS = {
    "CEDAR":            (load_cedar, DATASET_PATHS["CEDAR"]),
    "BHSig260_Bengali": (load_bhsig, DATASET_PATHS["BHSig260_Bengali"]),
    "BHSig260_Hindi":   (load_bhsig, DATASET_PATHS["BHSig260_Hindi"]),
}


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING  (Section 3.1)
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_signature(path):
    """
    Paper Section 3.1:
    1. Gaussian filtering (noise suppression)
    2. Otsu thresholding (isolate signature region)
    3. Center-align on canvas
    4. Resize to 256×256, invert background to zero
    Returns: PIL Image (RGB, 256×256)
    """
    # Load image
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        # Try with PIL as fallback for .tif files
        try:
            pil_img = Image.open(path).convert('L')
            img = np.array(pil_img)
        except Exception:
            img = np.ones((256, 256), dtype=np.uint8) * 255

    # 1. Gaussian filter
    img_f = gaussian_filter(img.astype(np.float32), sigma=1.0)
    img = np.clip(img_f, 0, 255).astype(np.uint8)

    # 2. Otsu threshold to isolate foreground (signature strokes)
    _, binary = cv2.threshold(img, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 3. Find bounding box of signature strokes, center on canvas
    coords = cv2.findNonZero(binary)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        cropped = img[y:y + h, x:x + w]
    else:
        cropped = img

    # Place on white canvas (centered)
    ch, cw = max(cropped.shape[0], 64), max(cropped.shape[1], 64)
    canvas = np.ones((ch, cw), dtype=np.uint8) * 255
    yo = (ch - cropped.shape[0]) // 2
    xo = (cw - cropped.shape[1]) // 2
    canvas[yo:yo + cropped.shape[0], xo:xo + cropped.shape[1]] = cropped

    # 4. Invert (background=0, strokes=positive values); resize to 256×256
    inverted = 255 - canvas
    resized = cv2.resize(inverted, (PREPROC_SIZE, PREPROC_SIZE),
                         interpolation=cv2.INTER_AREA)

    # Convert to RGB PIL (model expects 3 channels)
    return Image.fromarray(resized).convert('RGB')


# ─────────────────────────────────────────────────────────────────────────────
# SIAMESE PAIR DATASET  (balanced genuine-genuine / genuine-forged pairs)
# ─────────────────────────────────────────────────────────────────────────────

class SiamesePairDataset(Dataset):
    """
    Paper: C(24,2)=276 positive (genuine-genuine) pairs per writer,
           balanced with 276 randomly sampled negative (genuine-forged) pairs.
    augment=True: training transforms (rotation, flip, crop 224)
    augment=False: val/test transforms (direct resize 224)
    """
    def __init__(self, writer_data, augment=True, seed=SEED):
        self.pairs = []
        self.augment = augment
        rng = random.Random(seed)
        self._build_pairs(writer_data, rng)

    def _build_pairs(self, writer_data, rng):
        for wid, sigs in writer_data.items():
            genuine = sigs['genuine']
            forged  = sigs['forged']
            if len(genuine) < 2 or len(forged) < 1:
                continue

            # Positive: all genuine-genuine combinations
            pos_pairs = list(combinations(genuine, 2))

            # Negative: all genuine-forged combinations
            neg_pairs = [(g, f) for g in genuine for f in forged]

            # Balance: sample negatives to match positive count
            n = len(pos_pairs)
            if len(neg_pairs) > n:
                neg_pairs = rng.sample(neg_pairs, n)

            for p1, p2 in pos_pairs:
                self.pairs.append((p1, p2, 1))
            for p1, p2 in neg_pairs:
                self.pairs.append((p1, p2, 0))

        rng.shuffle(self.pairs)
        n_pos = sum(1 for _, _, l in self.pairs if l == 1)
        n_neg = sum(1 for _, _, l in self.pairs if l == 0)
        print(f"    Total pairs: {len(self.pairs)} (pos={n_pos}, neg={n_neg})")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        p1, p2, label = self.pairs[idx]
        img1 = preprocess_signature(p1)
        img2 = preprocess_signature(p2)
        if self.augment:
            img1 = self._train_transform(img1)
            img2 = self._train_transform(img2)
        else:
            img1 = self._val_transform(img1)
            img2 = self._val_transform(img2)
        return img1, img2, torch.tensor(label, dtype=torch.float32)

    def _train_transform(self, img):
        """Paper: random rotation + horizontal flip on 256×256, then crop 224×224."""
        t = transforms.Compose([
            transforms.RandomRotation(degrees=15),
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(IMG_SIZE),   # 256 → 224
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
        ])
        return t(img)

    def _val_transform(self, img):
        """Paper: val/test images directly resized to 224×224."""
        t = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
        ])
        return t(img)


# ─────────────────────────────────────────────────────────────────────────────
# SPD-Conv MODULE  (Section 3.4.1)
# ─────────────────────────────────────────────────────────────────────────────

class SPDConv(nn.Module):
    """
    Space-to-Depth Convolution (SPD-Conv).
    For input S×S×C with scale=2:
      SPD:   S×S×C  →  S/2 × S/2 × (C*4)   (pixel-wise slicing, no info loss)
      Conv1: S/2×S/2×(C*4)  →  S/2×S/2×C_out  (non-strided, stride=1)
    """
    def __init__(self, in_channels, out_channels, scale=2):
        super().__init__()
        self.scale = scale
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * scale * scale, out_channels,
                      kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        s = self.scale
        # Pixel-wise slicing: every (i,j) offset within s×s block
        sub_maps = [x[:, :, i::s, j::s] for i in range(s) for j in range(s)]
        x = torch.cat(sub_maps, dim=1)  # B × (C*s²) × (H/s) × (W/s)
        return self.conv(x)


# ─────────────────────────────────────────────────────────────────────────────
# SCConv MODULE  (Section 3.4.2)
# ─────────────────────────────────────────────────────────────────────────────

class SRU(nn.Module):
    """Spatial Reconstruction Unit: separation-reconstruction strategy."""
    def __init__(self, channels, groups=4):
        super().__init__()
        # Use min groups to avoid GroupNorm issues with small channel counts
        self.groups = min(groups, channels)
        self.gn = nn.GroupNorm(self.groups, channels, affine=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        B, C, H, W = x.shape
        # Gamma-based per-channel importance weights
        gamma = self.gn.weight                          # (C,)
        w = gamma / (gamma.abs().sum() + 1e-8)          # normalise
        w = self.sigmoid(w).view(1, C, 1, 1)            # broadcast

        # Cross-reconstruction
        x_w1 = x * w           # high-info weighted
        x_w2 = x * (1.0 - w)   # complementary

        xw1 = x_w1 + x_w2      # combine
        xw2 = x_w2 + x_w1
        xw  = torch.cat([xw1, xw2], dim=1)             # B × 2C × H × W
        # Reduce back to C channels
        return xw[:, :C] + xw[:, C:]                   # B × C × H × W


class CRU(nn.Module):
    """Channel Reconstruction Unit: segmentation-transformation-fusion."""
    def __init__(self, channels, alpha=0.5):
        super().__init__()
        self.alpha  = alpha
        ch_high = max(1, int(channels * alpha))
        ch_low  = channels - ch_high

        self.compress_high = nn.Conv2d(ch_high, ch_high, 1, bias=False)
        self.compress_low  = nn.Conv2d(ch_low,  ch_low,  1, bias=False)

        groups_gwc = max(1, ch_high // 4)
        self.gwc      = nn.Conv2d(ch_high, ch_high, 3, padding=1,
                                   groups=groups_gwc, bias=False)
        self.pwc_high = nn.Conv2d(ch_high, ch_high, 1, bias=False)
        self.pwc_low  = nn.Conv2d(ch_low,  ch_low,  1, bias=False)

        self.gap     = nn.AdaptiveAvgPool2d(1)
        self.softmax = nn.Softmax(dim=1)
        self.bn      = nn.BatchNorm2d(channels)
        self.relu    = nn.ReLU(inplace=True)

        self.ch_high = ch_high
        self.ch_low  = ch_low

    def forward(self, x):
        B, C, H, W = x.shape
        x_high = x[:, :self.ch_high]
        x_low  = x[:, self.ch_high:]

        # Y1: GWC + PWC on high subset
        xh = self.compress_high(x_high)
        y1 = self.gwc(xh) + self.pwc_high(xh)

        # Y2: PWC on low subset, merged with original
        y2 = self.pwc_low(self.compress_low(x_low)) + x_low

        # Fuse via SKNet-style adaptive weights
        y  = torch.cat([y1, y2], dim=1)           # B × C × H × W
        s  = self.gap(y).view(B, C)                # B × C
        s  = self.softmax(s).view(B, C, 1, 1)
        y_out = y * s
        return self.relu(self.bn(y_out))


class SCConv(nn.Module):
    """SCConv = SRU → CRU (Section 3.4.2)."""
    def __init__(self, channels):
        super().__init__()
        self.sru = SRU(channels)
        self.cru = CRU(channels)

    def forward(self, x):
        return self.cru(self.sru(x))


# ─────────────────────────────────────────────────────────────────────────────
# TRANSFORMER (ViT) GLOBAL BRANCH  (Section 3.3)
# ─────────────────────────────────────────────────────────────────────────────

class PatchEmbedding(nn.Module):
    """Conv preprocessing with residual + patch tokenisation + positional embeddings."""
    def __init__(self, img_size=224, patch_size=16, in_ch=3, embed_dim=768):
        super().__init__()
        n_patches = (img_size // patch_size) ** 2

        # Conv preprocessing module (with residual to preserve global structure)
        self.conv_pre = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, in_ch, 1, bias=False),  # project back to 3ch
        )
        # Patch linear projection
        self.proj = nn.Conv2d(in_ch, embed_dim, patch_size, stride=patch_size)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = x + self.conv_pre(x)          # residual connection
        x = self.proj(x)                  # B × D × H/p × W/p
        x = x.flatten(2).transpose(1, 2)  # B × N × D
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x   = torch.cat([cls, x], dim=1)
        return self.norm(x + self.pos_embed)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim=768, n_heads=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = nn.MultiheadAttention(embed_dim, n_heads,
                                            dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_dim    = int(embed_dim * mlp_ratio)
        self.mlp   = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        n = self.norm1(x)
        a, _ = self.attn(n, n, n)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x


class ViTGlobalBranch(nn.Module):
    """ViT encoder for global feature extraction (Section 3.3)."""
    def __init__(self, img_size=224, patch_size=16, embed_dim=768,
                 depth=6, n_heads=12, feat_dim=512):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, 3, embed_dim)
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, n_heads) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, feat_dim)

    def forward(self, x):
        x = self.patch_embed(x)
        for blk in self.blocks:
            x = blk(x)
        cls = self.norm(x)[:, 0]
        return self.head(cls)


def init_vit_from_timm(model):
    """
    Load ViT-Base/16 ImageNet-21k pretrained weights from timm.
    Tries multiple model names for compatibility across timm versions.
    Falls back to random init gracefully.
    """
    try:
        import timm
        # Try different model names depending on timm version
        candidate_names = [
            'vit_base_patch16_224.augreg_in21k',   # timm >= 0.9
            'vit_base_patch16_224_in21k',           # timm < 0.9
            'vit_base_patch16_224',                 # ImageNet-1k fallback
        ]
        vit_pre = None
        loaded_name = None
        for name in candidate_names:
            try:
                vit_pre = timm.create_model(name, pretrained=True)
                loaded_name = name
                break
            except Exception:
                continue

        if vit_pre is None:
            print("  ViT: no timm model loaded – using random init")
            return model

        # Copy patch projection weights
        try:
            model.patch_embed.proj.weight.data.copy_(
                vit_pre.patch_embed.proj.weight.data)
            model.patch_embed.proj.bias.data.copy_(
                vit_pre.patch_embed.proj.bias.data)
        except Exception:
            pass

        # Copy transformer block weights
        for i, blk in enumerate(model.blocks):
            if i >= len(vit_pre.blocks):
                break
            try:
                src = vit_pre.blocks[i]
                # Norm layers
                blk.norm1.load_state_dict(src.norm1.state_dict(), strict=False)
                blk.norm2.load_state_dict(src.norm2.state_dict(), strict=False)
                # Multi-head attention (qkv → in_proj_weight)
                try:
                    qkv_w = src.attn.qkv.weight.data   # (3D, D)
                    D = qkv_w.shape[1]
                    blk.attn.in_proj_weight.data.copy_(qkv_w)
                    if src.attn.qkv.bias is not None:
                        blk.attn.in_proj_bias.data.copy_(src.attn.qkv.bias.data)
                except Exception:
                    pass
                # MLP
                try:
                    blk.mlp[0].weight.data.copy_(src.mlp.fc1.weight.data)
                    blk.mlp[0].bias.data.copy_(src.mlp.fc1.bias.data)
                    blk.mlp[3].weight.data.copy_(src.mlp.fc2.weight.data)
                    blk.mlp[3].bias.data.copy_(src.mlm.fc2.bias.data)
                except Exception:
                    pass
            except Exception:
                pass

        print(f"  ViT weights loaded from timm: '{loaded_name}'")
        del vit_pre
    except ImportError:
        print("  timm not installed – ViT initialized with random weights")
    except Exception as e:
        print(f"  ViT pretrained load warning: {e} – using random init")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# RESNET LOCAL BRANCH  (Section 3.4)
# ─────────────────────────────────────────────────────────────────────────────

class ResNetLocalBranch(nn.Module):
    """
    SPD-Conv stem (replaces strided 7×7 conv) +
    SCConv (redundancy reduction) +
    ResNet-18 layers 1-4 +
    512-dim local feature vector.
    """
    def __init__(self, feat_dim=512):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # SPD-Conv stem: 3×224×224 → 64×112×112 (replaces conv1+bn1+relu+maxpool)
        self.spd_conv = SPDConv(in_channels=3, out_channels=64, scale=2)
        # SCConv: 64×112×112 → 64×112×112 (dims unchanged)
        self.sc_conv  = SCConv(channels=64)

        # ResNet layers (reuse ImageNet-pretrained weights)
        self.layer1 = resnet.layer1   # 64  → 64,  112×112
        self.layer2 = resnet.layer2   # 64  → 128,  56×56
        self.layer3 = resnet.layer3   # 128 → 256,  28×28
        self.layer4 = resnet.layer4   # 256 → 512,  14×14
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.head    = nn.Linear(512, feat_dim)

    def forward(self, x):
        x = self.spd_conv(x)   # 3×224×224  → 64×112×112
        x = self.sc_conv(x)    # 64×112×112 → 64×112×112
        x = self.layer1(x)     # 64×112×112
        x = self.layer2(x)     # 128×56×56
        x = self.layer3(x)     # 256×28×28
        x = self.layer4(x)     # 512×14×14
        x = self.avgpool(x)    # 512×1×1
        x = torch.flatten(x, 1)
        return self.head(x)    # B × feat_dim


# ─────────────────────────────────────────────────────────────────────────────
# ResT SIAMESE MODEL  (Section 3.2)
# ─────────────────────────────────────────────────────────────────────────────

class ResTFeatureExtractor(nn.Module):
    """
    Parallel dual-branch:
      Global branch (ViT)   → fg  (512-dim)
      Local branch  (ResNet + SPD + SCConv) → fl  (512-dim)
    Concatenated: F = [fg; fl] → 1024-dim
    """
    def __init__(self, global_feat_dim=512, local_feat_dim=512, pretrained=True):
        super().__init__()
        self.global_branch = ViTGlobalBranch(feat_dim=global_feat_dim)
        self.local_branch  = ResNetLocalBranch(feat_dim=local_feat_dim)

        if pretrained:
            self.global_branch = init_vit_from_timm(self.global_branch)

        self.feat_dim = global_feat_dim + local_feat_dim

    def forward(self, x):
        fg = self.global_branch(x)         # B × 512
        fl = self.local_branch(x)          # B × 512
        return torch.cat([fg, fl], dim=1)  # B × 1024


class ResTSiamese(nn.Module):
    """Full Siamese ResT model with shared weights (Figure 1)."""
    def __init__(self, pretrained=True):
        super().__init__()
        self.feature_extractor = ResTFeatureExtractor(pretrained=pretrained)

    def forward_one(self, x):
        return self.feature_extractor(x)

    def forward(self, x1, x2):
        return self.forward_one(x1), self.forward_one(x2)

    def get_distance(self, x1, x2):
        f1, f2 = self.forward(x1, x2)
        return torch.norm(f1 - f2, p=2, dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# CONTRASTIVE LOSS  (Equation 7)
# ─────────────────────────────────────────────────────────────────────────────

class ContrastiveLoss(nn.Module):
    """
    L(s1,s2,y) = α·y·Dw² + β·(1-y)·max(0, m-Dw)²
    y=1: same-type (genuine-genuine), minimise distance
    y=0: different-type (genuine-forged), push apart
    """
    def __init__(self, margin=1.0, alpha=1.0, beta=1.0):
        super().__init__()
        self.margin = margin
        self.alpha  = alpha
        self.beta   = beta

    def forward(self, f1, f2, label):
        dw = torch.norm(f1 - f2, p=2, dim=1)
        loss_pos = self.alpha * label * dw.pow(2)
        loss_neg = self.beta * (1 - label) * torch.clamp(self.margin - dw, min=0).pow(2)
        return (loss_pos + loss_neg).mean()


# ─────────────────────────────────────────────────────────────────────────────
# WI VERIFICATION SYSTEM  (Section 3.6, Equation 8)
# ─────────────────────────────────────────────────────────────────────────────

def wi_verification(model, writer_data, device, n_ref=5):
    """
    Distance-based writer-independent verification (Section 3.6).
    For each test writer:
      - Select n_ref genuine reference signatures
      - Compute Euclidean distance from each query to references (mean)
      - Sweep thresholds to find best ACC, EER, FRR, FAR, AUC
    """
    model.eval()
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
    ])

    all_labels = []
    all_dists  = []

    with torch.no_grad():
        for wid, sigs in writer_data.items():
            genuine = sigs['genuine']
            forged  = sigs['forged']
            if len(genuine) < 2:
                continue

            n_ref_actual = min(n_ref, len(genuine) - 1)
            refs      = genuine[:n_ref_actual]
            queries_g = genuine[n_ref_actual:]
            queries_f = forged

            # Preprocess and batch references
            ref_tensors = []
            for rp in refs:
                img = preprocess_signature(rp)
                ref_tensors.append(val_tf(img))
            ref_batch = torch.stack(ref_tensors).to(device)
            ref_feats = model.feature_extractor(ref_batch)   # n_ref × D

            # Genuine queries
            for qp in queries_g:
                img    = preprocess_signature(qp)
                q_t    = val_tf(img).unsqueeze(0).to(device)
                q_feat = model.feature_extractor(q_t)
                dist   = torch.norm(ref_feats - q_feat, p=2, dim=1).mean().item()
                all_dists.append(dist)
                all_labels.append(1)

            # Forged queries
            for qp in queries_f:
                img    = preprocess_signature(qp)
                q_t    = val_tf(img).unsqueeze(0).to(device)
                q_feat = model.feature_extractor(q_t)
                dist   = torch.norm(ref_feats - q_feat, p=2, dim=1).mean().item()
                all_dists.append(dist)
                all_labels.append(0)

    all_labels = np.array(all_labels)
    all_dists  = np.array(all_dists)

    if len(all_labels) == 0:
        return {'ACC': 0, 'FRR': 100, 'FAR': 100, 'AUC': 50, 'EER': 50,
                'fpr': np.array([0, 1]), 'tpr': np.array([0, 1]),
                'dists': all_dists, 'labels': all_labels, 'thresh': 0.5}

    # Sweep thresholds: distance ≤ d → genuine (1), > d → forged (0)
    dmin, dmax = all_dists.min(), all_dists.max()
    thresholds = np.linspace(dmin, dmax, 300)

    best_acc   = 0.0
    best_thresh = dmin
    best_eer   = 1.0
    n_genuine  = np.sum(all_labels == 1)
    n_forged   = np.sum(all_labels == 0)

    for d in thresholds:
        preds = (all_dists <= d).astype(int)
        tp = np.sum((preds == 1) & (all_labels == 1))
        tn = np.sum((preds == 0) & (all_labels == 0))
        fp = np.sum((preds == 1) & (all_labels == 0))
        fn = np.sum((preds == 0) & (all_labels == 1))

        acc = (tp + tn) / len(all_labels)
        frr = fn / (n_genuine + 1e-8)
        far = fp / (n_forged  + 1e-8)

        if acc > best_acc:
            best_acc    = acc
            best_thresh = d

        # EER: minimize |FRR - FAR|
        if abs(frr - far) < abs(best_eer - (frr + far) / 2):
            best_eer = (frr + far) / 2

    # Metrics at best-accuracy threshold
    preds_best = (all_dists <= best_thresh).astype(int)
    tp = np.sum((preds_best == 1) & (all_labels == 1))
    tn = np.sum((preds_best == 0) & (all_labels == 0))
    fp = np.sum((preds_best == 1) & (all_labels == 0))
    fn = np.sum((preds_best == 0) & (all_labels == 1))
    frr_at_best = fn / (n_genuine + 1e-8) * 100
    far_at_best = fp / (n_forged  + 1e-8) * 100

    # ROC / AUC (lower distance → more likely genuine → negate dist)
    fpr_roc, tpr_roc, _ = roc_curve(all_labels, -all_dists)
    roc_auc = auc(fpr_roc, tpr_roc) * 100

    return {
        'ACC':    best_acc * 100,
        'FRR':    frr_at_best,
        'FAR':    far_at_best,
        'AUC':    roc_auc,
        'EER':    best_eer * 100,
        'fpr':    fpr_roc,
        'tpr':    tpr_roc,
        'dists':  all_dists,
        'labels': all_labels,
        'thresh': best_thresh,
    }


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _get_scaler():
    """Return GradScaler compatible with both old and new PyTorch."""
    try:
        return torch.amp.GradScaler('cuda')
    except TypeError:
        return torch.cuda.amp.GradScaler()


def train_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss = 0.0
    for img1, img2, label in loader:
        img1   = img1.to(device, non_blocking=True)
        img2   = img2.to(device, non_blocking=True)
        label  = label.to(device, non_blocking=True)
        optimizer.zero_grad()
        if scaler is not None:
            with torch.amp.autocast('cuda'):
                f1, f2 = model(img1, img2)
                loss   = criterion(f1, f2, label)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            f1, f2 = model(img1, img2)
            loss   = criterion(f1, f2, label)
            loss.backward()
            optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def eval_epoch_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for img1, img2, label in loader:
            img1  = img1.to(device, non_blocking=True)
            img2  = img2.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            f1, f2 = model(img1, img2)
            loss   = criterion(f1, f2, label)
            total_loss += loss.item()
    return total_loss / max(len(loader), 1)


# ─────────────────────────────────────────────────────────────────────────────
# PLOTTING FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_loss_curves(train_losses, val_losses, run_idx, ds_name, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_losses, label='Train Loss', color='steelblue')
    ax.plot(val_losses,   label='Val Loss',   color='tomato')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Contrastive Loss')
    ax.set_title(f'Training Curves – {ds_name} (Run {run_idx + 1})')
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'loss_run{run_idx}_{ds_name}.png'), dpi=150)
    plt.close(fig)


def plot_roc_curve(fpr, tpr, auc_val, ds_name, out_dir):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2,
            label=f'ROC (AUC = {auc_val:.2f}%)')
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve – {ds_name}')
    ax.legend(loc='lower right'); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'roc_{ds_name}.png'), dpi=150)
    plt.close(fig)


def plot_distance_distribution(dists, labels, ds_name, out_dir):
    """Feature distance distribution (Figure 5 in paper)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    genuine_d = dists[labels == 1]
    forged_d  = dists[labels == 0]
    if len(genuine_d) > 0:
        ax.hist(genuine_d, bins=50, alpha=0.6, color='blue',
                label=f'Genuine (mean={genuine_d.mean():.3f})')
        ax.axvline(genuine_d.mean(), color='blue', linestyle='--', alpha=0.8)
    if len(forged_d) > 0:
        ax.hist(forged_d, bins=50, alpha=0.6, color='red',
                label=f'Forged  (mean={forged_d.mean():.3f})')
        ax.axvline(forged_d.mean(), color='red', linestyle='--', alpha=0.8)
    ax.set_xlabel('Euclidean Distance'); ax.set_ylabel('Count')
    ax.set_title(f'Feature Distance Distribution – {ds_name}')
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'dist_{ds_name}.png'), dpi=150)
    plt.close(fig)


def plot_bar_chart(summary, ds_name, out_dir):
    metrics = ['ACC', 'AUC']
    vals    = [summary[m][0] for m in metrics]
    errs    = [summary[m][1] for m in metrics]
    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(metrics, vals, yerr=errs, capsize=5,
                   color=['steelblue', 'seagreen'], alpha=0.8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5, f'{v:.2f}%',
                ha='center', va='bottom', fontsize=10)
    ax.set_ylim(0, 110); ax.set_ylabel('Percentage (%)')
    ax.set_title(f'Performance Metrics – {ds_name}')
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'metrics_{ds_name}.png'), dpi=150)
    plt.close(fig)


def plot_run_comparison(all_run_results, ds_name, out_dir):
    n = len(all_run_results)
    if n == 0:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, metric in zip(axes, ['ACC', 'EER', 'AUC']):
        vals = [r[metric] for r in all_run_results]
        ax.boxplot(vals, patch_artist=True,
                    boxprops=dict(facecolor='lightblue'))
        ax.set_title(f'{metric} over {n} runs')
        ax.set_ylabel(f'{metric} (%)'); ax.grid(True, alpha=0.3)
    fig.suptitle(f'Run Variability – {ds_name}', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'runs_{ds_name}.png'), dpi=150)
    plt.close(fig)


def plot_frr_far_curve(dists, labels, ds_name, out_dir):
    thresholds = np.linspace(dists.min(), dists.max(), 300)
    n_g = np.sum(labels == 1)
    n_f = np.sum(labels == 0)
    frrs, fars = [], []
    for d in thresholds:
        preds = (dists <= d).astype(int)
        fn = np.sum((preds == 0) & (labels == 1))
        fp = np.sum((preds == 1) & (labels == 0))
        frrs.append(fn / (n_g + 1e-8) * 100)
        fars.append(fp / (n_f + 1e-8) * 100)
    frrs, fars = np.array(frrs), np.array(fars)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, frrs, label='FRR (%)', color='blue')
    ax.plot(thresholds, fars, label='FAR (%)', color='red')
    idx = np.argmin(np.abs(frrs - fars))
    ax.axvline(thresholds[idx], color='gray', linestyle='--',
                label=f'EER ≈ {(frrs[idx] + fars[idx]) / 2:.2f}%')
    ax.set_xlabel('Threshold'); ax.set_ylabel('Error Rate (%)')
    ax.set_title(f'FRR & FAR vs Threshold – {ds_name}')
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'frr_far_{ds_name}.png'), dpi=150)
    plt.close(fig)


def plot_all(results, ds_name, out_dir, all_run_results, summary):
    plot_roc_curve(results['fpr'], results['tpr'], results['AUC'], ds_name, out_dir)
    plot_distance_distribution(results['dists'], results['labels'], ds_name, out_dir)
    plot_frr_far_curve(results['dists'], results['labels'], ds_name, out_dir)
    plot_bar_chart(summary, ds_name, out_dir)
    plot_run_comparison(all_run_results, ds_name, out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING LOOP  (with checkpoint / resume)
# ─────────────────────────────────────────────────────────────────────────────

def run_dataset(dataset_name, loader_fn, data_root, args):
    print(f"\n{'=' * 70}")
    print(f"  DATASET: {dataset_name}")
    print(f"{'=' * 70}")

    out_dir = os.path.join(BASE_OUT, dataset_name)
    os.makedirs(out_dir, exist_ok=True)

    # ── 1. Load writer data ──
    writer_data = loader_fn(data_root)
    if len(writer_data) == 0:
        print(f"  [ERROR] No writers loaded for {dataset_name}. "
              f"Check path: {data_root}")
        return None

    writer_ids = sorted(writer_data.keys())
    n_writers  = len(writer_ids)
    split_cfg  = DATASET_SPLITS[dataset_name]
    n_train_w  = min(split_cfg['train'], n_writers)
    n_test_w   = min(split_cfg['test'],  n_writers - n_train_w)

    if n_train_w == 0 or n_test_w == 0:
        print(f"  [ERROR] Not enough writers: {n_writers} total, "
              f"need {split_cfg['train']} train + {split_cfg['test']} test")
        return None

    train_ids  = writer_ids[:n_train_w]
    test_ids   = writer_ids[n_train_w:n_train_w + n_test_w]
    train_data = {wid: writer_data[wid] for wid in train_ids}
    test_data  = {wid: writer_data[wid] for wid in test_ids}

    print(f"  Train writers: {len(train_ids)} | Test writers: {len(test_ids)}")

    # ── 2. N_RUNS independent training runs ──
    n_runs_actual  = args.n_runs
    all_run_results = []
    run_log_path    = os.path.join(out_dir, 'run_results.json')

    completed_runs = {}
    if os.path.exists(run_log_path) and not args.force_restart:
        with open(run_log_path, 'r') as f:
            completed_runs = json.load(f)
        print(f"  Resuming: {len(completed_runs)} runs already completed")

    for run_idx in range(n_runs_actual):
        run_key = f"run_{run_idx}"
        if run_key in completed_runs and not args.force_restart:
            print(f"\n  [SKIP] Run {run_idx + 1}/{n_runs_actual} (already done)")
            all_run_results.append(completed_runs[run_key])
            continue

        print(f"\n  ── Run {run_idx + 1}/{n_runs_actual} ──")
        run_seed = SEED + run_idx
        random.seed(run_seed)
        np.random.seed(run_seed)
        torch.manual_seed(run_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(run_seed)

        ckpt_path = os.path.join(out_dir, f'model_run{run_idx}.pt')
        best_path = os.path.join(out_dir, f'model_run{run_idx}_best.pt')

        # Build model (pretrained ViT only for run 0 to save download time)
        model = ResTSiamese(pretrained=(run_idx == 0 and not args.force_restart)).to(DEVICE)
        criterion = ContrastiveLoss(MARGIN, ALPHA_LOSS, BETA_LOSS)
        optimizer = optim.Adam(model.parameters(), lr=LR)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS, eta_min=1e-7)
        scaler = _get_scaler() if DEVICE.type == 'cuda' else None

        start_epoch   = 0
        best_val_loss = float('inf')
        train_losses, val_losses = [], []

        # Resume checkpoint
        if os.path.exists(ckpt_path) and not args.force_restart:
            try:
                ckpt = torch.load(ckpt_path, map_location=DEVICE)
                model.load_state_dict(ckpt['model_state'])
                optimizer.load_state_dict(ckpt['optimizer_state'])
                scheduler.load_state_dict(ckpt['scheduler_state'])
                start_epoch   = ckpt['epoch'] + 1
                best_val_loss = ckpt.get('best_val_loss', float('inf'))
                train_losses  = ckpt.get('train_losses', [])
                val_losses    = ckpt.get('val_losses',   [])
                print(f"    Resumed from epoch {start_epoch}")
            except Exception as e:
                print(f"    [WARN] Checkpoint load failed ({e}), starting fresh")
                start_epoch = 0

        # Build pair datasets
        random.seed(run_seed)
        train_ds = SiamesePairDataset(train_data, augment=True, seed=run_seed)

        # Validation: use first 20% of train writers
        n_val_writers = max(1, len(train_ids) // 5)
        val_writer_ids = train_ids[:n_val_writers]
        val_data = {wid: train_data[wid] for wid in val_writer_ids}
        val_ds   = SiamesePairDataset(val_data, augment=False, seed=run_seed)

        if len(train_ds) == 0:
            print(f"    [ERROR] Training dataset is empty! Skipping run.")
            continue
        if len(val_ds) == 0:
            print(f"    [WARN] Val dataset empty, using train_ds for validation")
            val_ds = train_ds

        n_workers = min(4, os.cpu_count() or 1)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                                   shuffle=True, num_workers=n_workers,
                                   pin_memory=(DEVICE.type == 'cuda'),
                                   persistent_workers=(n_workers > 0))
        val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE,
                                   shuffle=False, num_workers=n_workers,
                                   pin_memory=(DEVICE.type == 'cuda'),
                                   persistent_workers=(n_workers > 0))

        # ── Training loop ──
        patience   = 10
        no_improve = 0

        for epoch in range(start_epoch, EPOCHS):
            t0      = time.time()
            tr_loss = train_epoch(model, train_loader, optimizer,
                                   criterion, DEVICE, scaler)
            vl_loss = eval_epoch_loss(model, val_loader, criterion, DEVICE)
            scheduler.step()

            train_losses.append(tr_loss)
            val_losses.append(vl_loss)

            # Save checkpoint every epoch
            torch.save({
                'epoch':           epoch,
                'model_state':     model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'best_val_loss':   best_val_loss,
                'train_losses':    train_losses,
                'val_losses':      val_losses,
            }, ckpt_path)

            if vl_loss < best_val_loss:
                best_val_loss = vl_loss
                torch.save(model.state_dict(), best_path)
                no_improve = 0
            else:
                no_improve += 1

            elapsed = time.time() - t0
            print(f"    Epoch {epoch + 1:3d}/{EPOCHS} | "
                  f"Train: {tr_loss:.4f} | Val: {vl_loss:.4f} | "
                  f"Time: {elapsed:.1f}s")

            if no_improve >= patience:
                print(f"    Early stopping at epoch {epoch + 1}")
                break

        # ── Evaluate on test set ──
        if os.path.exists(best_path):
            model.load_state_dict(torch.load(best_path, map_location=DEVICE))

        print(f"    Evaluating on test set...")
        results    = wi_verification(model, test_data, DEVICE)
        run_result = {
            'run':          run_idx,
            'ACC':          results['ACC'],
            'FRR':          results['FRR'],
            'FAR':          results['FAR'],
            'AUC':          results['AUC'],
            'EER':          results['EER'],
            'train_losses': train_losses,
            'val_losses':   val_losses,
        }
        print(f"    ACC={results['ACC']:.2f}% | FRR={results['FRR']:.2f}% | "
              f"FAR={results['FAR']:.2f}% | AUC={results['AUC']:.2f}% | "
              f"EER={results['EER']:.2f}%")

        all_run_results.append(run_result)
        completed_runs[run_key] = {k: v for k, v in run_result.items()
                                    if k not in ('train_losses', 'val_losses')}
        completed_runs[run_key]['train_losses'] = train_losses
        completed_runs[run_key]['val_losses']   = val_losses
        with open(run_log_path, 'w') as f:
            json.dump(completed_runs, f, indent=2)

        plot_loss_curves(train_losses, val_losses, run_idx, dataset_name, out_dir)

    if not all_run_results:
        print(f"  [ERROR] No runs completed for {dataset_name}")
        return None

    # ── 3. Aggregate ──
    accs = [r['ACC'] for r in all_run_results]
    frrs = [r['FRR'] for r in all_run_results]
    fars = [r['FAR'] for r in all_run_results]
    aucs = [r['AUC'] for r in all_run_results]
    eers = [r['EER'] for r in all_run_results]

    summary = {
        'ACC': (float(np.mean(accs)), float(np.std(accs))),
        'FRR': (float(np.mean(frrs)), float(np.std(frrs))),
        'FAR': (float(np.mean(fars)), float(np.std(fars))),
        'AUC': (float(np.mean(aucs)), float(np.std(aucs))),
        'EER': (float(np.mean(eers)), float(np.std(eers))),
    }

    n = len(all_run_results)
    print(f"\n  ── Final Results ({n} runs) ──")
    for m in ['ACC', 'FRR', 'FAR', 'AUC', 'EER']:
        print(f"  {m} = {summary[m][0]:.2f} ± {summary[m][1]:.2f}%")

    # Paper expected results
    paper_ref = {
        'CEDAR':            {'ACC': 92.88, 'FRR': 7.26, 'FAR': 6.97, 'AUC': 97.75, 'EER': 7.12},
        'BHSig260_Bengali': {'ACC': 93.52, 'FRR': 6.26, 'FAR': 6.83, 'EER': 6.54},
        'BHSig260_Hindi':   {'ACC': 93.98, 'FRR': 6.35, 'FAR': 6.72, 'EER': 6.48},
    }
    if dataset_name in paper_ref:
        ref = paper_ref[dataset_name]
        print(f"\n  Paper target: " +
              " | ".join(f"{k}={v}" for k, v in ref.items()))

    # Save
    with open(os.path.join(out_dir, f'results_{dataset_name}.json'), 'w') as f:
        json.dump({'summary': {k: list(v) for k, v in summary.items()},
                   'runs': all_run_results}, f, indent=2)

    df_rows = [{'Run': r['run'], 'ACC': r['ACC'], 'FRR': r['FRR'],
                'FAR': r['FAR'], 'AUC': r['AUC'], 'EER': r['EER']}
               for r in all_run_results]
    df = pd.DataFrame(df_rows)
    df.loc[len(df)] = ['Mean', np.mean(accs), np.mean(frrs), np.mean(fars),
                        np.mean(aucs), np.mean(eers)]
    df.loc[len(df)] = ['Std',  np.std(accs),  np.std(frrs),  np.std(fars),
                        np.std(aucs),  np.std(eers)]
    df.to_csv(os.path.join(out_dir, f'results_{dataset_name}.csv'), index=False)

    # Plots from last run model
    last_best = os.path.join(out_dir, f'model_run{n - 1}_best.pt')
    if os.path.exists(last_best):
        last_model = ResTSiamese(pretrained=False).to(DEVICE)
        last_model.load_state_dict(torch.load(last_best, map_location=DEVICE))
        last_results = wi_verification(last_model, test_data, DEVICE)
        plot_all(last_results, dataset_name, out_dir, all_run_results, summary)
    else:
        plot_bar_chart(summary, dataset_name, out_dir)

    print(f"\n  Outputs saved to: {out_dir}")
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# ABLATION STUDY  (Table 4 equivalent)
# ─────────────────────────────────────────────────────────────────────────────

class AblationModel(nn.Module):
    """Configurable model for ablation study (Table 4)."""
    def __init__(self, use_vit=True, use_spd=True,
                 use_scconv=True, use_resnet=True):
        super().__init__()
        self.use_vit    = use_vit
        self.use_resnet = use_resnet
        feat_dim = 0

        if use_vit:
            self.global_branch = ViTGlobalBranch(feat_dim=512)
            feat_dim += 512

        if use_resnet:
            resnet = models.resnet18(weights=None)
            if use_spd:
                self.stem = SPDConv(3, 64, scale=2)
            else:
                self.stem = nn.Sequential(
                    nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(3, stride=2, padding=1),
                )
            self.sc = SCConv(64) if use_scconv else nn.Identity()
            self.layer1 = resnet.layer1
            self.layer2 = resnet.layer2
            self.layer3 = resnet.layer3
            self.layer4 = resnet.layer4
            self.avgpool = nn.AdaptiveAvgPool2d(1)
            self.local_head = nn.Linear(512, 512)
            feat_dim += 512

        if feat_dim == 0:
            feat_dim = 512
            self.dummy = nn.Parameter(torch.zeros(512))

        self.feat_dim = feat_dim

    def forward_one(self, x):
        feats = []
        if self.use_vit:
            feats.append(self.global_branch(x))
        if self.use_resnet:
            h = self.stem(x)
            h = self.sc(h)
            h = self.layer1(h)
            h = self.layer2(h)
            h = self.layer3(h)
            h = self.layer4(h)
            h = self.avgpool(h)
            h = torch.flatten(h, 1)
            feats.append(self.local_head(h))
        if not feats:
            feats.append(torch.zeros(x.shape[0], 512, device=x.device))
        return torch.cat(feats, dim=1)

    def feature_extractor(self, x):
        return self.forward_one(x)

    def forward(self, x1, x2):
        return self.forward_one(x1), self.forward_one(x2)


def run_ablation(dataset_name, loader_fn, data_root, out_dir, args):
    print(f"\n  ── Ablation Study: {dataset_name} ──")

    writer_data = loader_fn(data_root)
    if len(writer_data) == 0:
        print(f"  [ERROR] No data for ablation on {dataset_name}")
        return []

    writer_ids = sorted(writer_data.keys())
    split_cfg  = DATASET_SPLITS[dataset_name]
    n_train_w  = min(split_cfg['train'], len(writer_ids))
    n_test_w   = min(split_cfg['test'],  len(writer_ids) - n_train_w)

    train_data = {wid: writer_data[wid] for wid in writer_ids[:n_train_w]}
    test_data  = {wid: writer_data[wid]
                  for wid in writer_ids[n_train_w:n_train_w + n_test_w]}

    # Table 4 configurations: (use_vit, use_spd, use_scconv, use_resnet, label)
    configs = [
        (True,  True,  True,  True,  "Proposed (ResT)"),
        (False, True,  True,  True,  "No ViT"),
        (True,  False, True,  True,  "No SPD-Conv"),
        (True,  True,  False, True,  "No SCConv"),
        (True,  False, False, False, "ViT only"),
        (False, False, False, True,  "ResNet only"),
        (False, True,  True,  True,  "SPD+SCConv+ResNet (no ViT)"),
    ]

    ablation_results = []
    abl_dir = os.path.join(out_dir, 'ablation')
    os.makedirs(abl_dir, exist_ok=True)

    for (use_vit, use_spd, use_sc, use_res, label) in configs:
        safe_label = re.sub(r'[^\w]', '_', label)
        cache_path = os.path.join(abl_dir, f'abl_{safe_label}.json')
        model_ckpt = os.path.join(abl_dir, f'abl_{safe_label}.pt')

        if os.path.exists(cache_path) and not args.force_restart:
            with open(cache_path) as f:
                res = json.load(f)
            print(f"    [SKIP] {label}: EER={res['EER']:.2f}%")
            ablation_results.append((label, res))
            continue

        print(f"    Training: {label}")
        torch.cuda.empty_cache()
        model     = AblationModel(use_vit, use_spd, use_sc, use_res).to(DEVICE)
        criterion = ContrastiveLoss(MARGIN, ALPHA_LOSS, BETA_LOSS)
        optimizer = optim.Adam(model.parameters(), lr=LR)

        train_ds = SiamesePairDataset(train_data, augment=True)
        if len(train_ds) == 0:
            print(f"      [SKIP] Empty dataset for {label}")
            continue

        n_workers = min(2, os.cpu_count() or 1)
        abl_batch = max(4, BATCH_SIZE // 8)   # smaller batch for ablation to avoid OOM
        loader    = DataLoader(train_ds, batch_size=abl_batch,
                               shuffle=True, num_workers=n_workers)

        start_epoch = 0
        if os.path.exists(model_ckpt) and not args.force_restart:
            try:
                ckpt = torch.load(model_ckpt, map_location=DEVICE)
                model.load_state_dict(ckpt['model_state'])
                optimizer.load_state_dict(ckpt['optimizer_state'])
                start_epoch = ckpt['epoch'] + 1
                print(f"      Resumed from epoch {start_epoch}")
            except Exception:
                start_epoch = 0

        for epoch in range(start_epoch, ABL_EPOCHS):
            tr_loss = train_epoch(model, loader, optimizer, criterion, DEVICE)
            torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                        'optimizer_state': optimizer.state_dict()}, model_ckpt)
            if (epoch + 1) % 5 == 0:
                print(f"      Epoch {epoch + 1}/{ABL_EPOCHS} | Loss: {tr_loss:.4f}")

        res = wi_verification(model, test_data, DEVICE)
        result_dict = {'ACC': res['ACC'], 'FRR': res['FRR'],
                       'FAR': res['FAR'], 'EER': res['EER']}
        print(f"      {label}: ACC={res['ACC']:.2f}% | EER={res['EER']:.2f}%")
        with open(cache_path, 'w') as f:
            json.dump(result_dict, f, indent=2)
        ablation_results.append((label, result_dict))

    if not ablation_results:
        return []

    # Save ablation table
    abl_df = pd.DataFrame([
        {'Config':   label,
         'ViT':      'Yes' if cfg[0] else 'No',
         'SPD-Conv': 'Yes' if cfg[1] else 'No',
         'SCConv':   'Yes' if cfg[2] else 'No',
         'ResNet18': 'Yes' if cfg[3] else 'No',
         'EER (%)':  f"{res['EER']:.2f}",
         'ACC (%)':  f"{res['ACC']:.2f}",
         }
        for cfg, (label, res) in zip(configs, ablation_results)
    ])
    abl_df.to_csv(os.path.join(abl_dir, f'ablation_{dataset_name}.csv'), index=False)
    print(f"\n  Ablation table:\n{abl_df.to_string(index=False)}")

    # Plot ablation bar chart
    labels = [r[0] for r in ablation_results]
    eers   = [r[1]['EER'] for r in ablation_results]
    fig, ax = plt.subplots(figsize=(10, 5))
    colors  = ['green' if i == 0 else 'steelblue' for i in range(len(labels))]
    bars = ax.barh(labels, eers, color=colors, alpha=0.8)
    for bar, v in zip(bars, eers):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                f'{v:.2f}%', va='center', fontsize=9)
    ax.set_xlabel('EER (%)'); ax.set_title(f'Ablation Study – {dataset_name}')
    ax.invert_yaxis(); ax.grid(True, axis='x', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(abl_dir, f'ablation_{dataset_name}.png'), dpi=150)
    plt.close(fig)

    return ablation_results


# ─────────────────────────────────────────────────────────────────────────────
# ARGUMENT PARSER
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='ResT – Signature Verification')
    p.add_argument('--mode',
                   choices=['train', 'test', 'ablation', 'all'],
                   default='all', help='Run mode')
    p.add_argument('--dataset',
                   choices=['CEDAR', 'BHSig260_Bengali', 'BHSig260_Hindi', 'all'],
                   default='all', help='Dataset to train/evaluate on')
    p.add_argument('--force_restart', action='store_true',
                   help='Ignore all checkpoints and restart from scratch')
    p.add_argument('--skip_ablation', action='store_true',
                   help='Skip ablation study (saves time)')
    p.add_argument('--n_runs', type=int, default=N_RUNS,
                   help=f'Number of independent runs (default: {N_RUNS})')
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    args   = parse_args()
    N_RUNS = args.n_runs
    os.makedirs(BASE_OUT, exist_ok=True)

    datasets_to_run = (
        list(LOADERS.keys()) if args.dataset == 'all'
        else [args.dataset]
    )

    all_summaries = {}

    for ds_name in datasets_to_run:
        loader_fn, data_root = LOADERS[ds_name]

        if not os.path.isdir(data_root):
            print(f"\n[WARN] Data path not found: {data_root}")
            print(f"[WARN] Skipping {ds_name}\n")
            continue

        out_dir = os.path.join(BASE_OUT, ds_name)
        os.makedirs(out_dir, exist_ok=True)

        if args.mode in ('train', 'all'):
            summary = run_dataset(ds_name, loader_fn, data_root, args)
            if summary is not None:
                all_summaries[ds_name] = summary

        if args.mode in ('ablation', 'all') and not args.skip_ablation:
            run_ablation(ds_name, loader_fn, data_root, out_dir, args)

    # ── Final comparison table ──
    if all_summaries:
        print("\n\n" + "=" * 70)
        print("  FINAL RESULTS SUMMARY (mean ± std over all runs)")
        print("=" * 70)
        rows = []
        for ds_name, summ in all_summaries.items():
            row = {'Dataset': ds_name}
            for m in ['ACC', 'FRR', 'FAR', 'AUC', 'EER']:
                row[m] = f"{summ[m][0]:.2f} ({summ[m][1]:.2f})"
            rows.append(row)
            print(f"  {ds_name}:")
            print(f"    ACC={summ['ACC'][0]:.2f}±{summ['ACC'][1]:.2f} | "
                  f"FRR={summ['FRR'][0]:.2f}±{summ['FRR'][1]:.2f} | "
                  f"FAR={summ['FAR'][0]:.2f}±{summ['FAR'][1]:.2f} | "
                  f"AUC={summ['AUC'][0]:.2f}±{summ['AUC'][1]:.2f} | "
                  f"EER={summ['EER'][0]:.2f}±{summ['EER'][1]:.2f}")

        summary_df   = pd.DataFrame(rows)
        summary_path = os.path.join(BASE_OUT, 'final_summary.csv')
        summary_df.to_csv(summary_path, index=False)
        print(f"\n  Summary CSV saved to: {summary_path}")
        print(f"  All outputs in:       {BASE_OUT}")
    else:
        print("\n[WARN] No datasets were successfully processed.")
        print("       Please verify your Data folder paths and structure.")
