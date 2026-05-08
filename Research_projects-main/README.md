# Research Projects – Offline Signature Verification

This repository contains three offline signature verification projects implemented and reproduced from recent research papers in the field of deep learning and computer vision for biometric authentication.

The projects focus on writer-independent offline signature verification using transfer learning, CNNs, Transformers, handcrafted feature extraction, and hybrid deep learning approaches.

---

# Repository Structure

```text
Research_projects/
│
├── ResT/
│   ├── rest_train.py
│   ├── rest_requirements.txt
│   ├── rest_COMMANDS.txt
│   ├── ResT Offline Signature Verification.pptx
│   └── Vision Transformers.pdf
│
├── SignaLearn/
│   ├── train.py
│   ├── requirements.txt
│   ├── COMMANDS.txt
│   ├── SignaLearn_Signature_Verification.pptx
│   └── signalearn.pdf
│
├── signature_verification/
│   └── signature_system.py
│
└── README.md
```

---

# Projects Included

## 1. ResT – Offline Signature Verification using ResNet + Transformer

This project is a reproduction of the research work:

**“Writer-Independent Offline Signature Verification Using Local and Global Feature Fusion”** 

### Main Idea

The model combines:

* ResNet for extracting local stroke-level features
* Vision Transformer (ViT) for extracting global structural information
* SPD-Conv module
* SCConv module

The architecture learns both:

* Local signature patterns
* Global signature structures

to distinguish genuine and forged signatures.

### Features

* Writer-independent verification
* Siamese framework
* Local + global feature fusion
* Transformer-based feature learning
* SPD-Conv and SCConv integration
* Multi-scale representation learning

### Files

| File                                       | Purpose                    |
| ------------------------------------------ | -------------------------- |
| `rest_train.py`                            | Main training pipeline     |
| `rest_requirements.txt`                    | Dependencies               |
| `rest_COMMANDS.txt`                        | Execution commands         |
| `Vision Transformers.pdf`                  | Related reference material |
| `ResT Offline Signature Verification.pptx` | Project presentation       |

### Dataset Used

Public offline signature datasets such as:

* GPDS
* CEDAR
* BHSig-Hindi
* BHSig-Bengali

(as mentioned in the original paper)

---

## 2. SignaLearn – Transfer Learning Based Signature Verification

This project reproduces the paper:

**“Transfer Learning Based Approach for Reliable Handwritten Signature Verification with SignaLearn”** 

### Main Idea

The project uses:

* VGG19 Transfer Learning
* Feature extraction using pretrained CNNs
* Traditional machine learning classifiers

to classify signatures as:

* Genuine
* Forged

### Features

* Transfer learning with VGG19
* Feature extraction pipeline
* Machine learning classification
* Subject-wise evaluation
* Cross-dataset validation
* Lightweight compared to training CNNs from scratch

### Classifiers Used

* Random Forest
* SVM
* XGBoost
* Gradient Boosting
* Extra Trees
* KNN
* Logistic Regression
* AdaBoost
* Naive Bayes

### Files

| File                                     | Purpose                                  |
| ---------------------------------------- | ---------------------------------------- |
| `train.py`                               | Training and feature extraction pipeline |
| `requirements.txt`                       | Dependencies                             |
| `COMMANDS.txt`                           | Execution commands                       |
| `signalearn.pdf`                         | Original paper                           |
| `SignaLearn_Signature_Verification.pptx` | Project presentation                     |

### Dataset Used

* BHSig260
* CEDAR
* UTSig

---

## 3. signature_verification – Hybrid Custom Experiment

This is a custom experimental project created by combining ideas from both research papers.

### Main Idea

This project combines:

* SignGuard-style handcrafted feature extraction
* GWO optimization
* CS-LBP / OC-CSLBP feature descriptors
* VGG19 transfer learning
* Deep feature extraction

to test whether combining handcrafted and deep learning features improves verification accuracy on the same datasets.

### Combined Concepts

From traditional methods:

* CS-LBP
* OC-CSLBP
* GWO optimization

From deep learning methods:

* VGG19 transfer learning
* CNN-based feature extraction

### Goal

To experimentally evaluate whether hybrid handcrafted + deep learning approaches can improve:

* Accuracy
* Robustness
* Forgery detection capability

for offline signature verification.

### Files

| File                  | Purpose                    |
| --------------------- | -------------------------- |
| `signature_system.py` | Main hybrid implementation |

---

# Technologies Used

* Python
* TensorFlow / Keras
* OpenCV
* NumPy
* Scikit-learn
* XGBoost
* Deep Learning
* Transfer Learning
* Vision Transformers
* CNN Architectures

---

# Setup Instructions

## 1. Clone Repository

```bash
git clone <your-repository-link>
cd Research_projects
```

---

## 2. Install Dependencies

For each project:

### ResT

```bash
cd ResT
pip install -r rest_requirements.txt
```

### SignaLearn

```bash
cd SignaLearn
pip install -r requirements.txt
```

---

## 3. Run Projects

### ResT

```bash
python rest_train.py
```

### SignaLearn

```bash
python train.py
```

### Hybrid Signature Verification

```bash
python signature_system.py
```

---

# Research Purpose

These implementations were created for:

* Research understanding
* Experimental learning
* Reproduction of published work
* Comparative analysis of offline signature verification methods
* Exploring hybrid biometric verification architectures

---

# Notes

* The projects are implemented/reproduced for educational and research purposes.
* Original datasets and papers belong to their respective authors.
* Some implementations may contain modifications for experimentation and testing.

---

# References

1. **ResT Paper**
   “Writer-Independent Offline Signature Verification Using Local and Global Feature Fusion” 

2. **SignaLearn Paper**
   “Transfer Learning Based Approach for Reliable Handwritten Signature Verification with SignaLearn” 
