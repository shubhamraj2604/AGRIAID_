# Potato Leaf Disease Classification using Transfer Learning

## Motivation

Potato crops are vulnerable to a range of diseases and pests that, if left undetected, can significantly reduce yield. The goal of this project was to build an image classification model that can look at a photo of a potato leaf and automatically identify the underlying condition — helping farmers and agronomists catch problems early and reduce unnecessary pesticide use.

To do this, I trained deep learning models to classify potato leaf images into **7 categories**: 6 diseases/pests plus a healthy class.

**Dataset:** [Potato Leaf Disease Dataset (Uncontrolled Environment) — Google Drive](https://drive.google.com/drive/folders/1h0ElRzGiFMAiRLfLQYUDJxrLnqMh2ZsC?usp=drive_link)

---

## Dataset Details

- **Total images:** 3,081
- **Classes (7):** Bacteria, Fungi, Healthy, Nematode, Pest, Phytophthora, Virus
- **Split:** 70% train / 15% validation / 15% test

| Split | Images |
| --- | --- |
| Train | 2,153 |
| Validation | 459 |
| Test | 469 |

### Class distribution (imbalanced)

| Class | Images | Class Weight | Notes |
| --- | --- | --- | --- |
| Fungi | 753 | 0.58 | Most common class |
| Pest | 611 | 0.72 | Common |
| Bacteria | 569 | 0.77 | Fairly common |
| Virus | 532 | 0.83 | Common |
| Phytophthora | 347 | 1.27 | Medium frequency |
| Healthy | 201 | 2.19 | Relatively small |
| Nematode | 68 | 6.54 | Extremely rare |

Since the dataset is quite imbalanced (Nematode has only 68 images vs. 753 for Fungi), I used **class weighting** to make the loss function pay more attention to rare classes:

```
class_weight = Total_samples / (num_classes × samples_in_class)
```

This was computed using `sklearn.utils.class_weight.compute_class_weight` and passed into `model.fit(..., class_weight=class_weights)`.

---

## Attempt 1 — MobileNetV2 (Baseline)

My first attempt was to fine-tune **MobileNetV2**, a lightweight architecture that's a natural starting point for image classification when model size/speed matters (e.g. eventually deploying to a mobile app).

### Data pipeline

- Loaded images from Google Drive (`ImageDataGenerator`)
- Manually split the raw dataset folder into `train/val/test` (70/15/15) on disk
- Augmentation on training data: rotation (±20°), zoom (0.2), horizontal flip
- Rescaled pixel values (`1./255`)

### Architecture

```
Input (224 × 224 × 3)
↓
MobileNetV2 (ImageNet pretrained, frozen initially)
↓
GlobalAveragePooling2D
↓
Dense(128, ReLU)
↓
Dropout(0.5)
↓
Dense(7, Softmax)
```

### Model size

- Total parameters: 2,422,855
- Trainable: 164,871
- Non-trainable: 2,257,984
- Approx. size: ~9.2 MB

### Training setup

- Optimizer: Adam
- Loss: Categorical Cross-Entropy
- Batch size: 16
- **Stage 1 — Transfer learning:** backbone frozen, 10 epochs
- **Stage 2 — Fine-tuning:** unfroze the last 30 layers of the backbone, trained 5 more epochs at a lower learning rate (1e-5), with class weights applied

### Results

| Metric | Value |
| --- | --- |
| Validation accuracy | 67.76% |
| Test accuracy | 69.94% |

**Takeaway:** MobileNetV2 gave a reasonable baseline (~70% test accuracy), but it clearly struggled with rare classes like Nematode and with visually similar disease categories. This motivated trying a stronger backbone.

---

## Attempt 2 — EfficientNetB0 (Best Model)

Since MobileNetV2's accuracy wasn't sufficient for a reliable diagnosis tool, I switched to **EfficientNetB0**, which generally captures features more effectively, and paired it with a more careful two-phase training strategy, stronger augmentation, and hyperparameter tuning via **Weights & Biases (W&B)**.

> 🏆 **EfficientNetB0 + augmentation + two-phase fine-tuning + class weighting achieved ~86% test accuracy on the 7-class classification task.**

### Best hyperparameters (from W&B sweep)

| Hyperparameter | Value |
| --- | --- |
| Batch size | 32 |
| Learning rate | 1e-4 → 3e-5 (scheduled) |
| Dropout | 0.3 |
| Fine-tuned layers | Last ~30 |
| Epochs | 20 |

### Data pipeline

**1) Preprocessing**
- Resize to 224 × 224
- Prefetching for throughput

**2) Augmentation (training only)**
- RandomFlip
- RandomRotation(0.1)
- RandomZoom(0.1)
- RandomContrast(0.1)

> ✅ **Note:** Validation accuracy was sometimes higher than training accuracy. This is expected — augmentation and dropout make the training task artificially harder, while both are disabled during validation.

### Architecture

```
Input (224 × 224 × 3)
↓
EfficientNetB0 (feature extractor, ImageNet pretrained)
↓
GlobalAveragePooling2D
↓
BatchNormalization
↓
Dense(128, ReLU)
↓
Dropout(0.3)
↓
Dense(7, Softmax)
```

### Two-phase training

**Phase 1 — Feature extraction**
- Base model frozen
- Learning rate: 1e-4
- Epochs: 5

**Phase 2 — Fine-tuning**
- Unfroze the last ~30 layers of the backbone
- Learning rate: 3e-5
- Epochs: 20
- Class weights applied to handle imbalance

### Results

| Metric | Value |
| --- | --- |
| Training accuracy | 82.22% |
| Validation accuracy | 85.03% |
| Test accuracy | **86.06%** |

### Per-class performance

| Strength | Classes |
| --- | --- |
| Excellent | Bacteria, Phytophthora, Healthy |
| Good | Pest, Fungi |
| Needs improvement | Virus, Nematode |

Virus and Nematode remain the hardest classes — likely due to Nematode's very small sample size (68 images) and visual overlap between Virus symptoms and other categories.

---

## MobileNetV2 vs. EfficientNetB0

| | MobileNetV2 | EfficientNetB0 |
| --- | --- | --- |
| Test accuracy | 69.94% | **86.06%** |
| Model size | ~9.2 MB | Larger |
| Training strategy | Simple 2-stage | 2-phase + LR scheduling + W&B tuning |
| Augmentation | Basic (rotation, zoom, flip) | Flip, rotation, zoom, contrast |
| Best for | Fast/lightweight deployment | Accuracy-critical diagnosis |

Switching from MobileNetV2 to EfficientNetB0 — combined with better augmentation, a scheduled two-phase fine-tuning approach, and hyperparameter tuning — improved test accuracy by roughly **16 percentage points**.

---

## App-Facing Prediction Logic

The final model outputs a softmax probability distribution over the 7 classes. The highest-probability class is shown as the prediction, along with a confidence score, and the app adapts its messaging based on that confidence.

### Confidence interpretation

- **≥ 85%** → High confidence
- **60%–85%** → Moderate confidence
- **< 60%** → Low confidence (uncertain / early-stage)

### Display logic

- Confidence ≥ 85% → show high-confidence disease report
- 60% ≤ confidence < 85% → show moderate-confidence report + caution note
- Confidence < 60% → show early-stage/uncertain warning
- Predicted class = Healthy → show healthy report

### Diagnosis report template

```
Detected condition: <Disease Name>
Confidence score: <XX%>
Risk level: <Low / Medium / High>

Recommended action:
- <Action 1>
- <Action 2>
- <Action 3>

Additional advice:
- <Preventive / follow-up advice>
```

### Example outputs

**1) High-confidence disease**
```
Detected condition: Fungal infection
Confidence score: 88%
Risk level: High

Recommended action:
- Apply recommended fungicide as per local guidelines
- Avoid overhead irrigation
- Remove infected leaves if spread increases

Additional advice:
- Monitor the crop for the next 5–7 days
- Maintain proper field hygiene
```

**2) Low-confidence / early-stage**
```
⚠️ Detected condition: Possible early-stage disease
Confidence score: 52%
Risk level: Low to Moderate

Recommended action:
- No immediate treatment required
- Capture a new leaf image after 3–5 days
- Observe visible changes on the leaf

Additional advice:
- Early symptoms may be unclear
- Re-check before applying chemicals
```

**3) Healthy leaf**
```
Detected condition: Healthy leaf
Confidence score: 91%
Risk level: Low

Recommended action:
- No treatment required
- Continue regular crop monitoring

Additional advice:
- Maintain proper nutrition and irrigation
- Inspect plants weekly for early symptoms
```

---

## Real-World Application

This system can assist farmers and agronomists by:

- Detecting likely potato leaf diseases directly from a photo
- Providing confidence-aware guidance to avoid unnecessary pesticide use
- Supporting early intervention and ongoing monitoring recommendations

---

## Next Steps / Future Work

- Collect more images for the underrepresented Nematode class to improve recall
- Explore additional augmentation or targeted oversampling for Virus and Nematode
- Experiment with larger EfficientNet variants (B1/B2) or ensembling MobileNetV2 + EfficientNetB0
- Package the final EfficientNetB0 model for mobile/edge deployment (e.g. TFLite) for on-device inference