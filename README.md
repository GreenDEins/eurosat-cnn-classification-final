# EuroSAT CNN Classification — Land Use & Land Cover Mapping

> Comparative study of a compact custom CNN, MobileNetV2, and ResNet50 on the EuroSAT Sentinel-2 RGB dataset.
> Course: Machine Learning — Phase 3 (Final Report, Code & Presentation).

**Kaggle Notebook:** https://www.kaggle.com/code/arturyurchenko1/eurosat-cnn-classification-phase-2

---

## Headline Results

| Model | Test Accuracy | Macro F1 | Parameters | Notes |
|---|---|---|---|---|
| Custom CNN | **95.33 %** | 0.953 | 0.31 M | Best parameter efficiency |
| MobileNetV2 (transfer) | **97.04 %** | 0.970 | 2.27 M | Best size / accuracy trade-off |
| **ResNet50 (transfer)** | **98.05 %** | **0.980** | 23.61 M | Best overall accuracy |

All three models are evaluated on the same stratified 4,050-image test set. The ResNet50 result is in line with Helber et al. (2019), who report 98.57 % on the same dataset with a comparable setup. These numbers match the figures and tables in this repository and the final report exactly.

---

## Project Overview

This project addresses 10-class land-use / land-cover classification on 64×64 RGB patches from the European Space Agency's Sentinel-2 mission. Three CNN architectures are designed, trained, and compared under one identical pipeline:

1. **Custom CNN** — a compact VGG-style architecture (3 × Conv-BN blocks + global-average-pooling head) trained from scratch.
2. **MobileNetV2** — lightweight ImageNet-pretrained backbone, fine-tuned with a two-stage protocol.
3. **ResNet50** — deeper residual network, also ImageNet-pretrained, fine-tuned identically.

The whole pipeline runs end-to-end in a single Kaggle GPU notebook and produces every deliverable: training curves, confusion matrices, classification reports, ROC curves, Grad-CAM visualisations, an error analysis, and a final comparison table.

---

## Repository Structure

```
eurosat-cnn-classification/
├── README.md                                  # This file
├── LICENSE                                    # MIT License
├── requirements.txt                           # Python dependencies
├── .gitignore
│
├── notebooks/
│   └── eurosat_cnn_classification.ipynb       # Main pipeline (Kaggle-ready)
│
├── figures/                                   # 16 generated figures
│   ├── F1_class_distribution.png
│   ├── F2_class_samples.png
│   ├── F3_augmentation.png
│   ├── F4a_custom_cnn_curves.png
│   ├── F4b_mobilenet_curves.png
│   ├── F4c_resnet50_curves.png
│   ├── F5a_cm_custom.png
│   ├── F5b_cm_mobilenet.png
│   ├── F5c_cm_resnet.png
│   ├── F6_per_class_f1.png
│   ├── F7a_roc_resnet.png
│   ├── F7b_roc_mobilenet.png
│   ├── F7c_roc_custom.png
│   ├── F8_gradcam_custom.png
│   ├── F9_misclassifications.png
│   └── F_comparison_heatmap.png
│
├── tables/                                    # CSV result tables
│   ├── T3_model_comparison.csv                # Headline metrics, all 3 models
│   ├── T3_final_comparison.csv                # Final summary with parameters
│   └── T4_classification_report_resnet50.csv  # Per-class report (best model)
│
└── report/
    └── EuroSAT_CNN_Report.pdf                  # Final IEEE-format report
```

---

## Dataset

**EuroSAT** (Helber et al., 2019) — 27,000 labelled 64×64 RGB image patches from Sentinel-2 satellite imagery, distributed across 10 land-cover classes.

- Original dataset: https://github.com/phelber/EuroSAT
- Kaggle mirror used in this project: https://www.kaggle.com/datasets/apollo2506/eurosat-dataset
- Original paper: Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE JSTARS, 12(7), 2217–2226.

### Class distribution

| Class | # Images | Class | # Images |
|---|---|---|---|
| AnnualCrop | 3,000 | Pasture | 2,000 |
| Forest | 3,000 | PermanentCrop | 2,500 |
| HerbaceousVegetation | 3,000 | Residential | 3,000 |
| Highway | 2,500 | River | 2,500 |
| Industrial | 2,500 | SeaLake | 3,000 |

**Total:** 27,000 images, split 70 / 15 / 15 (train / val / test) with stratified sampling so every class keeps the same proportion in each set.

---

## How to Run

### Option A — Kaggle (recommended)

1. Open the Kaggle notebook (link at the top of this README).
2. Click **Copy & Edit** to fork it to your own account.
3. **+ Add Input** → search `EuroSAT` → add the dataset.
4. Settings → Accelerator → **GPU**.
5. **Run All**.

### Option B — Locally

Requires Python ≥ 3.10 and a CUDA-capable GPU.

```bash
git clone <your-repo-url>
cd eurosat-cnn-classification
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# download the dataset from one of the links above, then point DATA_DIR
# in the notebook to it, and run all cells.
jupyter lab notebooks/eurosat_cnn_classification.ipynb
```

---

## Methodology Highlights

**Two-stage transfer learning.** Stage 1 freezes the whole backbone and trains only the new 10-class head at a learning rate of 1e-3. Stage 2 unfreezes the top 30 convolutional layers and fine-tunes them at 1e-5. Every BatchNormalization layer is kept frozen throughout both stages so the ImageNet running statistics are preserved — without this fix the transfer-learning models under-perform badly under TensorFlow 2.16+/Keras 3.

**Augmentation in pixel space.** Flips, rotation (up to 20°), zoom (0.1), and contrast (0.1) are applied on raw [0, 255] pixels before each model's own preprocessing, and only on the training set.

**Input resolution.** Custom CNN reads images at the native 64×64; the transfer-learning models read them upsampled to 160×160, which the ImageNet backbones need for rich enough feature maps.

**Evaluation suite.** Overall accuracy; macro / weighted precision, recall, F1; per-class F1; confusion matrices; one-vs-rest ROC with per-class AUC; Grad-CAM saliency; and an error analysis of the most-confused class pairs.

---

## Selected Results

### ResNet50 — per-class F1

| Class | F1 | Class | F1 |
|---|---|---|---|
| AnnualCrop | 0.965 | Pasture | 0.963 |
| Forest | 0.991 | PermanentCrop | 0.952 |
| HerbaceousVegetation | 0.973 | Residential | 0.993 |
| Highway | 0.983 | River | 0.981 |
| Industrial | 0.995 | SeaLake | 1.000 |

Every class scores ≥ 0.95 F1. The hardest group is AnnualCrop ↔ PermanentCrop ↔ HerbaceousVegetation, where similar green / regular-pattern signatures cause modest confusion at the 10-metre ground sample distance.

---

## Reproducibility

- Fixed random seed applied to `random`, `numpy`, `tensorflow`, and `PYTHONHASHSEED`.
- Stratified split with a fixed `random_state`.
- All hyper-parameters are centralised in one configuration cell of the notebook.

---

## References

- Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification. *IEEE JSTARS*, 12(7), 2217–2226.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *CVPR*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *ICCV*.

---

## Author

**Artur Yurchenko** — Machine Learning course, Phase 3, June 2026.
University of Europe for Applied Sciences, Potsdam.

## License

Released under the MIT License — see `LICENSE`.
