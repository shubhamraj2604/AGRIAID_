# AgriAid — Rice Leaf Disease Detection Module
## Component of: AgriAid Multimodal Agricultural Advisory System
## Scope: Brown Spot Disease Detection

---

## 1. Context within AgriAid

AgriAid is a multimodal conversational AI system for soil-aware and crop-specific agricultural advisory. The full system spans six phases from soil classification to multilingual chatbot deployment.

**This module is one component of Phase 2** (Summer Research Internship) — specifically the computer vision sub-task of detecting and measuring rice leaf disease severity. It is designed to eventually plug into the broader AgriAid pipeline as a crop health monitoring feature.

**How this module fits into AgriAid:**
```
AgriAid Full Pipeline (future)
        │
        ├── Soil image classification (Phase 2 main)
        ├── Soil parameter estimation
        ├── Crop recommendation engine (Phase 3)
        ├── Conversational interface (Phase 4)
        │
        └── Rice Disease Detection ← THIS MODULE
                │
                Inputs: Rice leaf image
                Output: Disease name + Severity % + IRRI Grade
                Future: Feeds into crop advisory recommendations
```

---

## 2. Module Overview

**Goal:** Given a rice leaf image, automatically detect Brown Spot disease lesions and calculate severity using the IRRI standard grading scale.

**Current scope:** Brown Spot disease only (*Helminthosporium oryzae*). Other diseases will be added in future iterations using a classifier-router architecture.

**Dataset:** `riceleafsv3` on Kaggle (`dedeikhsandwisaputra/rice-leafs-disease-dataset`)
- Classes available: Bacterial Leaf Blight, Brown Spot, Healthy, Leaf Blast, Leaf Scald, Narrow Brown Spot
- Classes used: Brown Spot train folder only
- Total images: 350

---

## 3. What is Brown Spot Disease?

Brown Spot (*Helminthosporium oryzae*) is a fungal disease of rice. Each lesion has a characteristic two-part structure:

```
        [ yellow halo ring ]
      [   brown necrotic core  ]
        [ yellow halo ring ]
```

- **Brown necrotic core** — dead tissue where the fungus has fully killed the leaf cells. Dark reddish-brown colour.
- **Yellow halo** — dying tissue surrounding the core. Yellow-orange colour.

In the current implementation, only the **brown core** is counted toward severity — consistent with the IRRI standard.

---

## 4. Pipeline Architecture

```
Raw Rice Leaf Image (white background)
            │
            ▼
┌─────────────────────────────┐
│  STEP 1: Leaf Segmentation  │  Classical CV — HSV colour thresholding
│  Output: _mask.png          │  Isolates leaf from background
│          _leaf.png          │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  STEP 2: Lesion Detection   │  Foundation Model — SAM + HSV colour filter
│  Output: _sam_lesion.png    │  Finds brown spot lesions inside leaf only
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  STEP 3: Severity Formula   │  IRRI Standard
│  Severity = lesion/leaf×100 │  Maps pixel ratio to grade
└──────────────┬──────────────┘
               │
               ▼
     Disease: Brown Spot
     Severity: X.XX%
     IRRI Grade: Moderate
```

**Planned future architecture (multi-disease):**
```
Raw Image
    │
    ▼
EfficientNet-B0 Classifier   ← identifies disease from 6 classes
    │
    ├── Brown Spot   → Brown Spot severity module (this work)
    ├── Leaf Blast   → Leaf Blast severity module (future)
    ├── Bacterial    → Bacterial Blight module (future)
    └── Healthy      → No disease reported
```

---

## 5. Step 1 — Leaf Segmentation

### 5.1 What is HSV and Why Use It?

Camera images are stored as BGR (Blue, Green, Red) — three numbers per pixel. HSV converts this into three human-meaningful values:

| Channel | Meaning | Key property |
|---|---|---|
| **H — Hue** | The pure colour (0–180° in OpenCV) | Stable under lighting changes |
| **S — Saturation** | How vivid vs washed out (0–255) | 0=white/grey, 255=pure colour |
| **V — Value** | How bright vs dark (0–255) | 0=black, 255=bright |

**Why HSV over BGR?** A rice leaf photographed under bright sun and in shade will have very different BGR values but similar Hue values. HSV separates colour from lighting, making colour-based detection more reliable.

**Why HSV over deep learning for Step 1?** The dataset images have clean white backgrounds. For plain backgrounds, classical HSV thresholding is faster, fully explainable, and just as accurate as U-Net. Deep learning adds complexity without benefit here.

### 5.2 How Segmentation Works

```
Convert image BGR → HSV
        │
        ▼
Apply two HSV thresholds:

Range 1 (green-yellow leaf body):
  H: 25–95°  S: 20–255  V: 30–255
  Catches healthy green and yellow-green leaf tissue

Range 2 (brown lesion pixels):
  H: 0–25°   S: 30–255  V: 20–150
  Catches brown spots inside the leaf

        │
        ▼
Combine: mask = Range1 OR Range2

        │
        ▼
Morphological cleanup:
  MORPH_CLOSE (21×21 kernel) — fills holes
  MORPH_OPEN  (21×21 kernel) — removes noise

        │
        ▼
Binary mask: white=leaf, black=background
```

**Why two ranges?** Brown lesion pixels are not green — if only the green range is used, lesion pixels are classified as background and punched out as holes in the mask. Including them ensures the full leaf area is captured for accurate severity calculation.

### 5.3 How HSV Values Were Determined

HSV ranges were determined through three methods:
1. **Literature** — published rice disease papers consistently use H: 25–95 for green leaf segmentation
2. **Pixel sampling** — reading HSV values directly from sample pixels in test images
3. **Visual tuning** — adjusting based on observed mask quality

### 5.4 Step 1 Results

- 350 images processed in batch
- All 350 passed quality check (leaf coverage > 5%)
- Output files: `{stem}_mask.png` and `{stem}_leaf.png` per image

---

## 6. Step 2 — Lesion Detection

### 6.1 Why Pure HSV Failed for Lesions

Initial attempts used HSV thresholding directly for lesion detection. Three problems emerged:

| Problem | Root cause | Effect on severity |
|---|---|---|
| Dark lesion cores missed | Very dark pixels (V < 15) fall outside brown range | Underestimates severity |
| Leaf edge shadows detected | Shadow HSV overlaps with brown lesion range | Overestimates severity |
| Entire yellowed leaf detected | Yellow leaf tissue has same H as yellow halo | Severe overestimation (97–99%) |

These are **fundamental limitations of colour-only methods** — HSV cannot determine context (what surrounds a pixel) or shape.

### 6.2 What is SAM?

**SAM (Segment Anything Model)** is a foundation model by Meta AI, trained on 1 billion annotated masks. It can segment objects in images without task-specific training.

SAM works by:
1. Placing a dense grid of prompt points across the image
2. For each point, predicting the mask of the object at that location
3. Returning all candidate segments with confidence scores

**Reference:** Kirillov et al., "Segment Anything", ICCV 2023. https://arxiv.org/abs/2304.02643

### 6.3 SAM + HSV Filter Approach

Pure SAM finds every segment — leaf veins, shadows, healthy tissue, and lesions. A colour filter keeps only the brown (lesion) segments:

```
_leaf.png (black background from Step 1)
        │
        ▼
SAM generates all segments (typically 10–240 per image)
        │
        ▼
For each segment:
  ├── Extract region pixels
  ├── Check HSV colour: H:0–25, S:30+, V:10–210
  ├── If >20% of pixels are brown → keep as lesion
  └── Otherwise → discard
        │
        ▼
Merge kept segments → _sam_lesion.png (binary lesion mask)
```

**Why SAM + colour filter outperforms pure HSV:**

| Method | Boundary quality | False positives | Missed lesions |
|---|---|---|---|
| Pure HSV | Jagged, pixel-level | High (edges, shadows) | High (dark cores) |
| Pure SAM | Clean, object-level | Very high (all segments) | Low |
| SAM + HSV filter | Clean, object-level | Low (colour-filtered) | Medium |

SAM provides clean object boundaries; the HSV filter selects only brown objects from those boundaries. Each method compensates for the other's weakness.

### 6.4 SAM Configuration

```python
SamAutomaticMaskGenerator(
    points_per_side        = 64,   # dense grid → finds smaller lesions
    pred_iou_thresh        = 0.82, # confidence threshold
    stability_score_thresh = 0.88, # mask stability
    crop_n_layers          = 2,    # extra pass for small spots
    min_mask_region_area   = 50,   # ignore segments < 50px
)

# Colour filter threshold
brown_ratio_threshold = 0.20  # segment must be >20% brown pixels
```

### 6.5 SAM Batch Results

| Metric | Value |
|---|---|
| Total images processed | 350 |
| Processing time per image | ~45 seconds (Colab T4 GPU) |
| Total batch time | ~4.3 hours |
| Suspicious masks (>60% severity) | ~15–20 images — flagged for review |

---

## 7. Step 3 — Severity Formula

### 7.1 IRRI Standard Formula

```
Severity (%) = (lesion pixels / total leaf pixels) × 100
```

This directly mirrors how plant pathologists assess severity in the field — by estimating what fraction of the leaf surface is covered by lesions.

### 7.2 IRRI Grade Scale

| Severity % | Grade |
|---|---|
| 0–1% | Trace |
| 1–5% | Mild |
| 5–25% | Moderate |
| 25–50% | Severe |
| > 50% | Very Severe |

**Source:** IRRI Standard Evaluation System for Rice (SES), 5th edition.

### 7.3 Pixel Count Validity

The pixel count method is appropriate because:
- It is the IRRI-recommended digital equivalent of visual assessment
- Each pixel is classified once — no double counting
- The formula produces results directly comparable to expert field assessments

The accuracy of the result depends entirely on the accuracy of the lesion mask — which is why Step 2 is the critical step.

---

## 8. The Core Challenge — Yellowing Ambiguity

This is the most important unsolved problem in the current pipeline.

### Why it exists

Rice leaves turn yellow due to four different causes:

| Cause | Appearance | Is it disease? |
|---|---|---|
| Brown Spot yellow halo | Ring around brown core | ✅ Yes |
| Brown Spot advanced infection | Whole leaf yellowing | ✅ Yes |
| Natural leaf ageing (senescence) | Tip-first yellowing | ❌ No |
| Nitrogen deficiency | Uniform pale yellowing | ❌ No |

All four produce pixels with H: 20–40° in HSV. **A colour-based system cannot distinguish them.**

### What actually distinguishes disease from natural yellowing

| Feature | Disease yellowing | Natural yellowing |
|---|---|---|
| Shape | Ring around a brown core | Spreads from tip/edge uniformly |
| Location | Scattered, random | Systematic — tip first or edges |
| Context | Brown core pixels nearby | No brown core nearby |
| Texture | Slightly necrotic | Smooth |

These are **spatial and contextual features** — not colour features. This is why U-Net is the correct long-term solution. U-Net learns from context around each pixel, not just the pixel's colour.

### Impact on current results

Images with generalised leaf yellowing produce false high severity scores (up to 98–99%). These images are:
- Flagged after batch processing (severity > 60%)
- Removed from U-Net training data
- Noted as a limitation in the methodology

### Report paragraph

> *"A key challenge identified in Brown Spot severity estimation is the spectral overlap between disease-related leaf yellowing and natural leaf senescence. Both phenomena occupy the same HSV hue range (H: 20–40°), making colour-based discrimination unreliable. This limitation affects all colour-thresholding approaches, including the SAM colour filter used in this work. Resolving this ambiguity requires a model that incorporates spatial context — such as U-Net — which can learn that yellow pixels adjacent to brown necrotic cores indicate disease, while isolated yellow regions do not."*

---

## 9. Known Limitations

### Step 1 — Leaf Segmentation

| Limitation | Description |
|---|---|
| Fixed HSV ranges | Cannot adapt to lighting variation across images |
| Non-white backgrounds | Grey or textured backgrounds cause HSV to include background in mask |
| Narrow leaves at angle | Very narrow leaves photographed diagonally may produce split masks |

### Step 2 — Lesion Detection

| Limitation | Description |
|---|---|
| Yellowing ambiguity | Cannot distinguish disease yellowing from natural senescence (core limitation) |
| Very dark cores (V < 10) | May be partially missed by colour filter |
| SAM speed | 45 seconds per image — unsuitable for real-time or mobile deployment |
| Fixed ratio threshold | brown_ratio = 0.20 does not adapt per-image |

### Step 3 — Severity Formula

| Limitation | Description |
|---|---|
| 2D pixel area only | Does not account for lesion depth or 3D structure |
| No coalescence detection | Multiple small spots merging (late-stage) affects clinical interpretation |
| Binary per-pixel | Boundary pixels are either fully included or excluded |

---

## 10. Problems Encountered During Development

| Problem | What happened | Resolution |
|---|---|---|
| Leaf mask split in two | Dense dark lesions broke green HSV continuity in centre | Accepted — gap does not affect pixel counts for severity |
| Brown range too broad | Leaf edges detected as lesions | Raised S minimum from 40 → 60 |
| SAM whole-leaf detection | Lowering ratio threshold too far (0.15) accepted green segments | Restored to 0.20 with tuned HSV range |
| Grey background images | HSV leaf segmentation included background texture | Flagged for manual review; excluded from U-Net training |
| Heavily yellowed leaves | SAM detected 97–99% severity on leaves with little visible brown | Flagged at >60% severity; noted as fundamental limitation |

---

## 11. Future Work

### 11.1 U-Net for Lesion Detection

U-Net is the correct long-term replacement for SAM + HSV colour filter in Step 2.

**Why U-Net solves the yellowing problem:**
- Learns from spatial context — yellow pixels near brown cores = disease
- Learns lesion shape — oval/circular patterns
- Learns texture differences — necrotic vs healthy tissue
- Not limited by fixed colour thresholds

**Training approach — SAM-assisted annotation:**

Since expert pixel-level annotations are unavailable, SAM-generated masks serve as pseudo-labels:

```
350 _leaf.png + _sam_lesion.png pairs
        │
        ▼
Review and remove masks where severity > 60%
(~15–20 images removed)
        │
        ▼
~330 cleaned pairs
        ▼
Split: 264 training / 66 validation (80/20)
        │
        ▼
Train U-Net:
  Input  → _leaf.png  (isolated leaf)
  Target → _sam_lesion.png  (binary lesion mask)
        │
        ▼
U-Net replaces SAM at inference — same output format
```

**Citation methodology for report:**
> *"Lesion masks were generated using SAM (Kirillov et al., 2023) and reviewed for quality, then used as pseudo ground truth for U-Net training — a SAM-assisted annotation approach."*

**After U-Net training:**

| Metric | SAM | U-Net (expected) |
|---|---|---|
| Inference speed | ~45 sec/image | < 1 sec/image |
| Mobile deployment | ❌ Too heavy | ✅ Yes |
| Yellowing problem | ❌ Cannot solve | ✅ Partially improves |
| Dark core detection | ⚠️ Partial | ✅ Better |

### 11.2 Multi-Disease Extension

Add EfficientNet-B0 classifier to support all six disease classes:

```
Raw Image
    │
    ▼
EfficientNet-B0 (fine-tuned on riceleafsv3)
    │
    ├── Brown Spot          → this module
    ├── Bacterial Leaf Blight → future module
    ├── Leaf Blast           → future module
    ├── Leaf Scald           → future module
    ├── Narrow Brown Spot    → future module
    └── Healthy              → no disease
```

### 11.3 Better Leaf Segmentation

For images with non-white backgrounds, train a U-Net leaf segmentation model:
- Input: original image
- Target: HSV-generated masks (used as pseudo-labels)
- Replaces the HSV Step 1 for complex background cases

---

## 12. Output Files Structure

```
MyDrive/
└── AGRIAID/
    ├── Potata_datasets/
    │   └── BROWN_SPOT/
    │       └── brown_spot/           ← 350 original input images
    └── output/
        ├── step1_masks/              ← Step 1 outputs (HSV)
        │   ├── {stem}_mask.png       ← binary leaf boundary mask
        │   ├── {stem}_leaf.png       ← isolated leaf on black background
        │   └── {stem}_overlay.png    ← HSV lesion overlay (reference)
        └── sam_masks/                ← Step 2 outputs (SAM)
            └── {stem}_sam_lesion.png ← binary lesion mask
```

---

## 13. Code Files

| File | Purpose | Cells |
|---|---|---|
| `agriaid_step1.py` | Leaf segmentation only | 7 |
| `agriaid_hsv_pipeline.py` | Full HSV pipeline Steps 1–4 with limitations | 9 |
| `agriaid_sam_phase1.py` | SAM lesion mask generation + batch processing | 10 |

---

## 14. Tools and Libraries

| Tool | Purpose |
|---|---|
| Python 3.x | Core language |
| OpenCV 4.13 | HSV conversion, thresholding, morphological ops |
| NumPy | Pixel array operations |
| SAM (Meta AI, 2023) | Lesion segmentation |
| PyTorch 2.x | SAM backend; future U-Net |
| Matplotlib | Visualisation and review panels |
| Google Colab T4 GPU | Training and inference environment |
| Google Drive | Dataset and output storage |
| Kaggle (`riceleafsv3`) | Source dataset |

---

## 15. References

1. Kirillov, A. et al. (2023). *Segment Anything*. ICCV 2023. https://arxiv.org/abs/2304.02643
2. IRRI. *Standard Evaluation System for Rice (SES)*. 5th edition. International Rice Research Institute.
3. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015.
4. Tan, M., & Le, Q. V. (2019). *EfficientNet: Rethinking Model Scaling for CNNs*. ICML 2019.
5. Dedeikhsandwisaputra. *Rice Leafs Disease Dataset (riceleafsv3)*. Kaggle. https://www.kaggle.com/datasets/dedeikhsandwisaputra/rice-leafs-disease-dataset