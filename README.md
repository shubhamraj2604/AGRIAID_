# 🌾 AgriAid
### A Multimodal AI System for Crop Health and Agricultural Advisory

---

## What is AgriAid?

AgriAid is a computer vision and AI research project aimed at helping farmers by analysing crop images and detecting plant diseases. The current work covers two areas completed so far:

- **PreProcessing** — exploratory data analysis and dataset observation
- **Disease Detection** — classification and severity estimation of crop diseases across rice and potato

---

## Repository Structure

```
AGRIAID_/
├── PreProcessing/          ← EDA, dataset exploration, observation notebooks
└── DISEASE/
    ├── Rice/               ← Brown Spot severity detection (HSV + SAM pipeline)
    │   └── INFO.md         ← Detailed technical documentation
    └── Potato/             ← 7-class disease classification (transfer learning)
        └── INFO.md         ← Detailed technical documentation
```

> 📄 For full technical details on any module, refer to the `INFO.md` inside each folder.

---

## PreProcessing

Observation and exploratory work on agricultural datasets:

- Dataset structure and class distribution analysis
- Image quality inspection across disease categories
- Visual pattern observation across crop types

**Tools:** Python, Jupyter Notebook, Matplotlib, NumPy, OpenCV

---

## Disease Detection

### 🥔 Potato — 7-Class Disease Classification

**Goal:** Classify a potato leaf image into one of 7 categories — 6 diseases/pests plus healthy.

**Dataset:** 3,081 images across 7 classes (Bacteria, Fungi, Healthy, Nematode, Pest, Phytophthora, Virus). Split: 70% train / 15% val / 15% test. Dataset is imbalanced — Nematode has only 68 images vs. 753 for Fungi. Class weighting was used to handle this.

**Two models were trained:**

#### Attempt 1 — MobileNetV2 (Baseline)

Lightweight architecture, two-stage training (frozen backbone → fine-tune last 30 layers).

| Metric | Value |
|---|---|
| Test accuracy | 69.94% |
| Model size | ~9.2 MB |

**Limitation:** Struggled with rare classes (Nematode) and visually similar disease categories. Not accurate enough for reliable diagnosis.

#### Attempt 2 — EfficientNetB0 (Best Model)

Stronger backbone with two-phase fine-tuning, stronger augmentation (flip, rotation, zoom, contrast), and hyperparameter tuning via **Weights & Biases (W&B)**.

| Metric | Value |
|---|---|
| Training accuracy | 82.22% |
| Validation accuracy | 85.03% |
| **Test accuracy** | **86.06%** |

**Limitation:** Virus and Nematode classes remain hardest — Nematode has too few samples (68 images) and Virus symptoms visually overlap with other categories.

**Prediction output includes confidence-aware messaging:**

| Confidence | Response |
|---|---|
| ≥ 85% | High-confidence disease report + treatment advice |
| 60–85% | Moderate-confidence report + caution note |
| < 60% | Early-stage / uncertain warning — re-check recommended |
| Healthy | No treatment required |

> 📄 See `DISEASE/Potato/INFO.md` for full architecture, training setup, per-class results, and W&B sweep details.

---

### 🌾 Rice — Brown Spot Severity Detection

**Goal:** Detect Brown Spot lesions in rice leaves and calculate disease severity using the IRRI standard.

**Disease:** Brown Spot (*Helminthosporium oryzae*) — fungal disease causing dark brown oval lesions with yellow halos.

**Dataset:** `riceleafsv3` on Kaggle — Brown Spot class, 350 images.

**Pipeline (3 steps):**

```
Leaf Image
    │
    ▼
Step 1: Leaf Segmentation    → HSV colour thresholding (OpenCV)
    │
    ▼
Step 2: Lesion Detection     → SAM (Meta AI) + HSV colour filter
    │
    ▼
Step 3: IRRI Severity        → lesion pixels / leaf pixels × 100
    │
    ▼
Severity % + IRRI Grade
```

**IRRI Grade Scale:**

| Severity % | Grade |
|---|---|
| 0–1% | Trace |
| 1–5% | Mild |
| 5–25% | Moderate |
| 25–50% | Severe |
| > 50% | Very Severe |

**Sample output:**
```
Disease      : Brown Spot
Leaf pixels  : 392,523
Lesion pixels: 41,017
Severity     : 10.45%
IRRI Grade   : Moderate
```

**Limitation:** HSV and SAM both rely on colour. Heavily yellowed leaves — whether from disease or natural senescence — produce the same colour signature, making reliable discrimination difficult without spatial/contextual learning.

> 📄 See `DISEASE/Rice/INFO.md` for full pipeline details, HSV tuning guide, SAM configuration, and batch results.

---

## Tech Stack

| Tool | Use |
|---|---|
| Python | Core language |
| OpenCV | Image processing, HSV segmentation |
| NumPy | Pixel array operations |
| TensorFlow / Keras | MobileNetV2, EfficientNetB0 training |
| SAM (Meta AI, 2023) | Rice lesion segmentation |
| PyTorch | SAM backend |
| Weights & Biases | Hyperparameter tuning (potato) |
| Matplotlib | Visualisation |
| Google Colab T4 GPU | Training and inference |
| Kaggle | Datasets |

---

## References

- Kirillov et al., *Segment Anything*, ICCV 2023 — https://arxiv.org/abs/2304.02643
- IRRI, *Standard Evaluation System for Rice (SES)*, 5th edition
- Tan & Le, *EfficientNet*, ICML 2019
- riceleafsv3 dataset — https://www.kaggle.com/datasets/dedeikhsandwisaputra/rice-leafs-disease-dataset
- Potato Leaf Disease Dataset — https://drive.google.com/drive/folders/1h0ElRzGiFMAiRLfLQYUDJxrLnqMh2ZsC
