# 🐦 CUB-200-2011 Fine-Grained Bird Classification with DINOv2 & Few-Shot Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1QqYnG535jPXWj1rbRLYGLFs-z-rDohRU?usp=sharing)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c)
![Transformers](https://img.shields.io/badge/HuggingFace-DINOv2-yellow)
![Streamlit](https://img.shields.io/badge/Demo-Streamlit-ff4b4b)

Fine-grained bird species recognition on **CUB-200-2011** (200 species, 11,788 images) comparing supervised CNN baselines, episodic **Prototypical Networks**, and self-supervised **DINOv2 (ViT-S/14 & ViT-B/14)** embeddings paired with **Cosine Prototype** and **Linear** classifiers — plus an interactive **Streamlit** demo supporting live **N-way K-shot** recognition without retraining.

---

## 🚀 Train & Reproduce on Google Colab

Run the complete training, feature extraction, episodic Few-Shot evaluation, and ablation pipeline directly on a free **T4 GPU**:

👉 **Google Colab Notebook:** [CUB200_FewShot_DINOv2_Colab.ipynb](https://colab.research.google.com/drive/1QqYnG535jPXWj1rbRLYGLFs-z-rDohRU?usp=sharing)

1. Open the Colab link above (or upload [`notebooks/CUB200_FewShot_DINOv2_Colab.ipynb`](notebooks/CUB200_FewShot_DINOv2_Colab.ipynb)).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run all cells (**Runtime → Run all**). The pipeline automatically:
   - Downloads and verifies the official `CUB_200_2011.tgz` dataset (~1.1 GB) from CaltechDATA.
   - Trains **ResNet-18 Baseline** (200-class supervised & 100-class meta-train) and **Prototypical Network (ResNet-18)** via episodic training.
   - Extracts frozen **DINOv2 (`facebook/dinov2-small` & `facebook/dinov2-base`)** representations and builds **L2-normalized Cosine Prototype** and **Logistic Regression** heads.
   - Runs unified **200-class** and **5-way 1-shot / 5-shot** evaluation across **600 shared episodes** (`seed=42`, 95% CI), ablation studies, and latency/VRAM benchmarks.
   - Packages checkpoints (`dinov2_cub_prototypes.pt`, `dinov2_small_cub_prototypes.pt`, `resnet_baseline_best.pth`, `protonet_best.pth`, `class_mapping.json`) for local inference.

---

## 📊 Benchmark Results (CUB-200-2011)

Evaluated on an NVIDIA Tesla T4 GPU (`seed=42`). Standard split: 5,994 train / 5,794 test across 200 classes. Few-Shot split: 100 meta-train / 50 meta-val / 50 meta-test disjoint classes (600 fixed episodes, 15 queries/class, ±95% CI).

### 1. Standard 200-Class & Few-Shot Accuracy

| Model | 200-Class Top-1 (%) | 200-Class Top-5 (%) | Macro F1 (%) | 5-way 1-shot (%) | 5-way 5-shot (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** (Fine-tuned Baseline) | 74.18 | 91.92 | 73.93 | 84.06 ± 0.74 | 94.94 ± 0.35 |
| **Prototypical Network** (ResNet-18) | — | — | — | 76.02 ± 0.88 | 93.68 ± 0.39 |
| **DINOv2 ViT-S/14** + Prototype | 85.62 | 97.19 | 85.45 | 95.19 ± 0.51 | 98.68 ± 0.23 |
| **DINOv2 ViT-S/14** + Linear | 88.76 | 98.19 | 88.71 | 95.12 ± 0.50 | 98.79 ± 0.23 |
| **DINOv2 ViT-B/14** + Prototype | 87.00 | 98.12 | 86.72 | **97.39 ± 0.44** | 98.98 ± 0.26 |
| **DINOv2 ViT-B/14** + Linear | **89.78** | **98.74** | **89.68** | 97.33 ± 0.44 | **99.02 ± 0.25** |

### 2. Ablation Study (DINOv2 ViT-S/14 + Prototype)

| Variant | 200-Class Top-1 (%) | 5-way 1-shot (%) | 5-way 5-shot (%) |
| :--- | :---: | :---: | :---: |
| CLS + Cosine + L2 Norm (default) | **85.62** | 95.19 ± 0.51 | 98.68 ± 0.23 |
| CLS + Euclidean (no L2 Norm) | 85.54 | **95.31 ± 0.51** | **98.70 ± 0.22** |
| CLS + Mean Patch Concat | 84.05 | 93.94 ± 0.55 | 98.48 ± 0.24 |
| Bounding-Box Crop Preprocessing | 82.10 | 93.31 ± 0.56 | 98.13 ± 0.26 |

### 3. Efficiency & Footprint (Tesla T4)

| Model | Train / Extract Time | Inference Latency (ms/img) | Peak VRAM (GB) | Artifact Size (MB) |
| :--- | :---: | :---: | :---: | :---: |
| ResNet-18 Baseline | 1,133.5 s | 2.41 ms | 0.99 GB | 43.11 MB |
| ProtoNet (ResNet-18) | 2,958.8 s | 3.09 ms | 1.34 GB | 42.71 MB |
| **DINOv2 ViT-S/14 + Prototype** | **65.9 s** | 7.86 ms | **0.52 GB** | **0.30 MB** |
| **DINOv2 ViT-B/14 + Prototype** | 73.0 s | 20.96 ms | 0.97 GB | **0.59 MB** |

---

## 📁 Repository Structure

```text
Bird-LTTNT/
├── notebooks/
│   └── CUB200_FewShot_DINOv2_Colab.ipynb   # Full end-to-end training & evaluation notebook (Google Colab)
├── colab_all_in_one.py                     # Standalone all-in-one training & evaluation script
├── src/
│   ├── __init__.py
│   ├── dataset.py                          # CUB-200-2011 parser, Standard & 100/50/50 FSL splits, EpisodicSampler
│   ├── models.py                           # ResNetBaseline, PrototypicalNetwork, DINOv2FeatureExtractor, Prototype head
│   ├── evaluator.py                        # 200-class metrics, fixed 600-episode Few-Shot eval (±95% CI), confusion analysis
│   └── utils.py                            # Seed locking, JSON/checkpoint helpers, latency & VRAM benchmarks
├── web_app/
│   ├── app.py                              # Interactive Streamlit web demo (200-class, Live Few-Shot, Side-by-Side)
│   └── inference.py                        # Unified inference engine (DINOv2 + Prototype & optional ResNet Baseline)
├── checkpoints/
│   ├── class_mapping.json                  # 200 CUB-200-2011 species labels
│   ├── dinov2_cub_prototypes.pt            # Precomputed DINOv2 ViT-B/14 prototype bank (200 × 768, 0.59 MB)
│   └── dinov2_small_cub_prototypes.pt      # Precomputed DINOv2 ViT-S/14 prototype bank (200 × 384, 0.30 MB)
├── sample_images/                          # Sample bird images for instant testing in the web demo
├── requirements.txt
└── README.md
```

---

## 🖥️ Run the Web Demo Locally

The precomputed DINOv2 prototype banks (`< 1 MB`) and sample images are included in the repository so you can run the demo immediately after cloning:

```bash
# 1. Clone repository
git clone https://github.com/cuongle4399/Bird-LTTNT.git
cd Bird-LTTNT

# 2. Create virtual environment & install dependencies
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt

# 3. Launch Streamlit demo
streamlit run web_app/app.py
```

Open `http://localhost:8501` in your browser.

### Demo Modes
1. **Standard 200-Species Recognition (`DINOv2 + Prototype`)** — Works out of the box with `checkpoints/dinov2_cub_prototypes.pt`. Displays Top-K probabilities, Cosine Similarity, inference latency, and out-of-domain low-confidence warnings.
2. **Live Few-Shot Learning (`N-way K-shot`)** — Upload 1–5 support images for 2–5 custom species (even unseen species outside CUB-200-2011) and classify any query image on the fly without retraining.
3. **Side-by-Side Comparison (`DINOv2 vs. ResNet-18`)** — Run the Colab notebook and place `resnet_baseline_best.pth` into `checkpoints/` to compare predictions side by side.
4. **System & Checkpoint Info** — Displays active device (`CUDA`/`CPU`), DINOv2 backbone, preprocessing config, and loaded checkpoints.

---

## 📚 References

- **CUB-200-2011**: Wah, C., Branson, S., Welinder, P., Perona, P., & Belongie, S. (2011). *The Caltech-UCSD Birds-200-2011 Dataset*. Caltech Technical Report CNS-TR-2011-001.
- **DINOv2**: Oquab, M., et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision*. Meta AI.
- **Prototypical Networks**: Snell, J., Swersky, K., & Zemel, R. (2017). *Prototypical Networks for Few-shot Learning*. NeurIPS 2017.
