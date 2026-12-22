# RoadScan: Pothole-600 Semantic Segmentation & Live ONNX Web Platform

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?style=flat-square&logo=vercel&logoColor=white)](https://roadscan-pothole600.vercel.app)
[![Inference API](https://img.shields.io/badge/API-Hugging%20Face%20Spaces-FFD21E?style=flat-square&logo=huggingface&logoColor=000000)](https://latief18-roadscan-pothole600-api.hf.space/health)
[![Model Hub](https://img.shields.io/badge/Models-ONNX%20Hub-18181B?style=flat-square&logo=onnx&logoColor=white)](https://huggingface.co/latief18/pothole600-onnx-segmentation)
[![Next.js](https://img.shields.io/badge/Frontend-Next.js%2015-000000?style=flat-square&logo=next.js&logoColor=white)](https://nextjs.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-dc2626?style=flat-square)](LICENSE)

An end-to-end computer vision research and deployment project for **pixel-level road pothole segmentation** on the **Pothole-600** benchmark, comparing six deep learning architectures (from-scratch baselines, ImageNet transfer learning, and 4-channel multimodal stereo-disparity fusion) plus two soft-voting ensembles, served online via **ONNX Runtime** inside a responsive **Desktop & Mobile** web application.

> **Live Application:** [https://roadscan-pothole600.vercel.app](https://roadscan-pothole600.vercel.app)  
> **Live API Health Endpoint:** [https://latief18-roadscan-pothole600-api.hf.space/health](https://latief18-roadscan-pothole600-api.hf.space/health)  
> **ONNX Model Repository:** [https://huggingface.co/latief18/pothole600-onnx-segmentation](https://huggingface.co/latief18/pothole600-onnx-segmentation)

---

## Abstract

Road potholes pose significant safety risks, vehicle damage, and infrastructure maintenance costs worldwide. Automated visual inspection using Convolutional Neural Networks (CNNs) faces three core engineering challenges: **small training sets**, **severe foreground-background class imbalance**, and **ambiguous visual cues** caused by shadows, wet asphalt, and surface patches.

This study conducts a controlled, reproducible benchmark on the official **Pothole-600** dataset (`240` training, `180` validation, `180` testing triplets at `384×384` resolution; `SEED = 42`). Across four experimental tracks (`NB 01`–`NB 04`), we evaluate:

1. **Baselines from scratch** (`SimpleCNN_Scratch` and `UNet_Scratch`),
2. **Transfer learning RGB models** (`UNet_ResNet34_Frozen`, `UNet_ResNet34_FineTune`, and `DeepLabV3P_EffNetB2`),
3. **4-channel multimodal fusion** (`UNet_ResNet34_4Ch_RGB_TDispG`) integrating transformed stereo disparity (`TDisp_G`) with ImageNet-adapted `conv1` weights, and
4. **Soft-voting probability ensembles** (`Ensemble_Equal_Top3` and `Ensemble_Weighted_Top3`).

On the held-out `180`-image test split, incorporating `TDisp_G` stereo geometry lifts single-model performance from **0.7183 IoU** (`UNet_ResNet34_FineTune`, RGB) to **0.7953 IoU** (`UNet_ResNet34_4Ch_RGB_TDispG`, Dice **0.8798**, Precision **0.9031**, Recall **0.8853**). Weighted soft-voting (`0.25 / 0.25 / 0.50`) achieves the highest overall benchmark at **0.7972 IoU** (Dice **0.8808**). For practical deployment, the production models are exported to **ONNX** (`3.8×`–`15.3×` CPU inference speedup over PyTorch) and deployed alongside an external **YOLOv8s-seg** comparison model in **RoadScan**, a live hybrid **Next.js (Vercel) + FastAPI/Gradio ONNX (Hugging Face Spaces ZeroGPU)** inspection platform supporting image upload, mobile camera capture, interactive ground-truth verification, and multi-model road dashcam video telemetry.

---

## Table of Contents

- [Abstract](#abstract)
- [1. Live Demo & Key Highlights](#1-live-demo--key-highlights)
- [2. Research Methodology](#2-research-methodology)
- [3. Dataset & Directory Structure](#3-dataset--directory-structure)
- [4. Model Architectures](#4-model-architectures)
  - [4.1 Baselines from Scratch (NB 01)](#41-baselines-from-scratch-nb-01)
  - [4.2 Transfer Learning RGB Models (NB 02 & NB 03)](#42-transfer-learning-rgb-models-nb-02--nb-03)
  - [4.3 Multimodal 4-Channel RGB + TDisp_G (NB 04)](#43-multimodal-4-channel-rgb--tdisp_g-nb-04)
  - [4.4 Weighted Soft-Voting Ensemble (NB 05)](#44-weighted-soft-voting-ensemble-nb-05)
- [5. Quantitative Benchmark Results (NB 05)](#5-quantitative-benchmark-results-nb-05)
- [6. Error Analysis & Visual Results](#6-error-analysis--visual-results)
- [7. External Model Comparison & Domain Shift Analysis (YOLOv8s-seg)](#7-external-model-comparison--domain-shift-analysis-yolov8s-seg)
- [8. Production Deployment Architecture & ONNX Performance](#8-production-deployment-architecture--onnx-performance)
  - [8.1 ONNX Runtime Speedup Summary](#81-onnx-runtime-speedup-summary)
  - [8.2 API Reference & cURL Examples](#82-api-reference--curl-examples)
- [9. Web Platform Features (Desktop & Mobile)](#9-web-platform-features-desktop--mobile)
- [10. Repository Structure](#10-repository-structure)
- [11. Local Quick-Start Guide](#11-local-quick-start-guide)
- [12. Notebooks, Report & Presentation Artifacts](#12-notebooks-report--presentation-artifacts)
- [13. References (APA 7th Edition)](#13-references-apa-7th-edition)
- [14. Contributors & Academic Attribution](#14-contributors--academic-attribution)
- [15. License](#15-license)

---

## 1. Live Demo & Key Highlights

| Highlight | Detail |
| --- | --- |
| **Live Web App** | [roadscan-pothole600.vercel.app](https://roadscan-pothole600.vercel.app) (Next.js 15 + Tailwind CSS v4, Desktop & Mobile) |
| **Live ONNX API** | [latief18-roadscan-pothole600-api.hf.space](https://latief18-roadscan-pothole600-api.hf.space/health) (FastAPI + Gradio ZeroGPU) |
| **Best Single Model** | `UNet_ResNet34_4Ch_RGB_TDispG` — **0.7953 Test IoU**, **0.8798 Dice**, **0.9031 Precision**, **0.8853 Recall** |
| **Best Ensemble** | `Ensemble_Weighted_Top3` — **0.7972 Test IoU**, **0.8808 Dice**, **0.9077 Precision**, **0.8817 Recall** |
| **Compact RGB Model** | `DeepLabV3P_EffNetB2` — `8.64M` params (`31.08 MB` ONNX), **0.7289 Test IoU**, lowest IoU variance (`±0.1159`) |
| **ONNX CPU Speedup** | `3.8×` faster (`DeepLabV3+`: `606.06 ms` → `157.86 ms`) and `15.3×` faster (`U-Net 4-Ch`: `4107.44 ms` → `268.09 ms`) |
| **External Benchmark** | `keremberke/yolov8s-pothole-segmentation` (`45.2 MB` ONNX, pure NumPy/Pillow decode, zero PyTorch in production) |
| **Pre-Bundled Video Clips** | 3 road clips (`Rangoon Road`, `Severe Pothole Road`, `Mumbai–Ahmedabad Hwy`) with dual-model overlays & synced JSON telemetry |

---

## 2. Research Methodology

The research workflow was executed in parallel across four team tracks (`NB 01`–`NB 04`) after a unified exploratory audit (`NB 00`), then evaluated under identical test conditions (`NB 05`) and reproduced end-to-end with `SEED = 42` (`NB 06`).

![End-to-End Experimental Methodology](docs/diagrams/en/01_research_methodology.png)

> Editable source file (all 6 English sheets): [`docs/diagrams/Architecture_Methodology_Pothole600_EN.drawio`](docs/diagrams/Architecture_Methodology_Pothole600_EN.drawio)  
> Original Indonesian diagram file: [`docs/diagrams/Diagram_Arsitektur_Metodologi_Pothole600.drawio`](docs/diagrams/Diagram_Arsitektur_Metodologi_Pothole600.drawio)

### Pipeline Summary
1. **Data Integrity Audit (`NB 00`):** Verified zero exact duplicates (`MD5`), confirmed perceptual hash separation across splits (`dHash`), measured class pixel imbalance, and computed training-partition statistics for `TDisp_G`.
2. **Preprocessing & Normalization:** Standardized all inputs to `384×384` resolution; applied ImageNet normalization (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`) to RGB channels and local training-split normalization (`mean = 0.26572`, `std = 0.29975`) to `TDisp_G`.
3. **Controlled Modeling (`NB 01`–`NB 04`):** Evaluated scratch baselines, frozen vs. fine-tuned pretrained encoders, dilated convolutions (`ASPP`), and 4-channel multimodal fusion with `Albumentations` data augmentation and early stopping.
4. **Fair Evaluation & Ensembling (`NB 05`):** Scored all 6 trained architectures plus 2 soft-voting ensembles on the identical 180-image test split using `IoU`, `Dice (F1)`, `Precision`, `Recall`, per-image variance (`Std IoU`), and size-bin error analysis.
5. **Reproducibility & Deployment (`NB 06` + Web):** Confirmed deterministic end-to-end execution (`SEED = 42`), exported the best RGB and multimodal checkpoints to ONNX, integrated `YOLOv8s-seg` as an external comparison model, and deployed online.

---

## 3. Dataset & Directory Structure

The project uses the official **Pothole-600** dataset introduced by Fan et al. (2020a), consisting of **600 stereo-derived triplets** (`1,800` PNG files in total). Each triplet pairs:
- **`rgb/`** — Forward-facing road surface RGB image,
- **`tdisp/`** — Transformed stereo disparity map (`TDisp_G`), highlighting geometric depth depressions regardless of shadows or surface discoloration, and
- **`label/`** — Pixel-accurate binary ground-truth pothole mask.

![Pothole-600 Official Dataset Directory Structure](docs/diagrams/en/06_dataset_directory_structure.png)

| Partition | Triplets | Share | Total Files (`.png`) | Purpose |
| --- | :---: | :---: | :---: | --- |
| `training/` | `240` | `40%` | `720` | Model optimization & augmentation |
| `validation/` | `180` | `30%` | `540` | Hyperparameter tuning & early stopping |
| `testing/` | `180` | `30%` | `540` | Final unbiased benchmark (`NB 05`) |
| **Total** | **`600`** | **`100%`** | **`1,800`** | — |

> **Note:** The full dataset is not stored in this Git repository due to size (`~213 MB`). Obtain it from the official [Pothole-600 project page](https://sites.google.com/view/pothole-600/dataset) or the [`large-road-damage-datalake/pothole600-segmentation`](https://github.com/large-road-damage-datalake/pothole600-segmentation) repository. A curated 6-sample subset (`rgb/`, `tdisp/`, `label/`) is bundled in [`frontend/public/samples/`](frontend/public/samples/) for instant interactive verification in the live web demo.

---

## 4. Model Architectures

### 4.1 Baselines from Scratch (NB 01)

Two baseline architectures are trained completely from random initialization to establish lower-bound performance on `240` training images and isolate the effect of **skip connections** (`SimpleCNN_Scratch` vs. `UNet_Scratch`).

![Baseline Architectures from Scratch](docs/diagrams/en/02_baseline_cnn_unet_scratch.png)

- **`SimpleCNN_Scratch` (`0.56M` params):** 4-stage `Conv 3×3 + BN + ReLU + MaxPool` encoder (`32 → 64 → 128 → 256`) paired with a `ConvTranspose2d` decoder without skip connections.
- **`UNet_Scratch` (`7.76M` params):** Classic symmetric encoder-decoder with a `512`-channel bottleneck (`24×24`) and full skip-connection concatenation to preserve boundary resolution.

### 4.2 Transfer Learning RGB Models (NB 02 & NB 03)

To overcome the small training split, two modern pretrained ImageNet encoder backbones are evaluated in **RGB-only** mode (`3 × 384 × 384`).

![Transfer Learning RGB Architectures](docs/diagrams/en/03_unet_resnet34_deeplabv3p.png)

- **`U-Net ResNet-34` (`24.44M` params, NB 02):** Compares **Frozen Encoder** (`IoU 0.5781`) against **End-to-End Fine-Tuning** (`IoU 0.7183`, a **`+0.1402` IoU** gain).
- **`DeepLabV3+ EfficientNet-B2` (`8.64M` params, NB 03):** Combines a compact `MBConv` backbone with **Atrous Spatial Pyramid Pooling (ASPP)** for multi-scale context. It reaches **0.7289 IoU** with **2.8× fewer parameters** than ResNet-34 and the **lowest test variance** (`±0.1159`) among all evaluated models.

### 4.3 Multimodal 4-Channel RGB + TDisp_G (NB 04)

Because purely visual cues struggle with dark shadows, puddles, and asphalt patches, `NB 04` concatenates normalized `TDisp_G` stereo disparity as a **4th input channel** (`4 × 384 × 384`).

![Multimodal 4-Channel Architecture](docs/diagrams/en/04_multimodal_4ch_rgb_tdispg.png)

- **Input Adaptation:** ResNet-34's first convolution (`conv1`) is expanded from `3` to `4` input channels: channels `1–3` preserve pretrained ImageNet RGB weights, while channel `4` is initialized with the **channel-wise mean of the RGB kernels**.
- **Training Objective:** Optimized using **Focal-Dice Loss** (balancing severe pixel sparsity and region overlap) with cosine learning-rate scheduling.
- **Impact:** Raises single-model Test IoU from **`0.7183` → `0.7953`** (**`+0.0770` IoU**, **`+10.7%` relative gain**) and Precision from `0.8486` → **`0.9031`**.

### 4.4 Weighted Soft-Voting Ensemble (NB 05)

The top three complementary models are combined at the **pixel probability level** before binarization at threshold `0.50`.

![Weighted Soft-Voting Ensemble](docs/diagrams/en/05_soft_voting_ensemble_top3.png)

$$\mathbf{P}_{\text{ens}} = 0.25\,\mathbf{P}_1 + 0.25\,\mathbf{P}_2 + 0.50\,\mathbf{P}_3$$

Where $\mathbf{P}_1$ = `UNet_ResNet34_FineTune`, $\mathbf{P}_2$ = `DeepLabV3P_EffNetB2`, and $\mathbf{P}_3$ = `UNet_ResNet34_4Ch_RGB_TDispG`. This yields the top overall benchmark score of **0.7972 IoU** and **0.8808 Dice**.

---

## 5. Quantitative Benchmark Results (NB 05)

All metrics below are reproduced verbatim from [`results/nb05_all_models_comparison.csv`](results/nb05_all_models_comparison.csv) on the **180-image held-out test partition** (threshold `0.50`).

| Rank | Model / Scheme | Notebook | Params (M) | Test IoU | Test Dice (F1) | Precision | Recall | Std IoU | PyTorch CPU (ms) |
| :---: | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`Ensemble_Weighted_Top3`** | `05_Ensemble` | `57.52` | **`0.7972`** | **`0.8808`** | **`0.9077`** | `0.8817` | `0.1243` | — |
| 2 | **`UNet_ResNet34_4Ch_RGB_TDispG`** ★ | `04_Multimodal` | `24.44` | **`0.7953`** | **`0.8798`** | `0.9031` | **`0.8853`** | `0.1234` | `4107.44` |
| 3 | `Ensemble_Equal_Top3` | `05_Ensemble` | `57.52` | `0.7811` | `0.8697` | `0.9004` | `0.8687` | `0.1323` | — |
| 4 | **`DeepLabV3P_EffNetB2`** ★ | `03_DeepLabV3P` | `8.64` | `0.7289` | `0.8373` | `0.8716` | `0.8307` | **`0.1159`** | `606.06` |
| 5 | `UNet_ResNet34_FineTune` | `02_UNet_ResNet34` | `24.44` | `0.7183` | `0.8205` | `0.8486` | `0.8439` | `0.1760` | `662.68` |
| 6 | `UNet_ResNet34_Frozen` | `02_UNet_ResNet34` | `24.44` | `0.5781` | `0.7051` | `0.7100` | `0.8190` | `0.2117` | `675.35` |
| 7 | `UNet_Scratch` | `01_Baseline` | `7.76` | `0.4588` | `0.5915` | `0.5684` | `0.8107` | `0.2276` | `709.21` |
| 8 | `SimpleCNN_Scratch` | `01_Baseline` | `0.56` | `0.4273` | `0.5479` | `0.5408` | `0.8212` | `0.2561` | `238.75` |

> ★ Models deployed live as ONNX Runtime inference endpoints in **RoadScan**.

### Model Comparison Chart

![Model Comparison on Pothole-600 Test Set](results/nb05_model_comparison.png)

### Training Convergence Curves

![Training Curves Across Tracks NB 01 to NB 04](results/nb05_training_curves.png)

---

## 6. Error Analysis & Visual Results

Per-image evaluation across pothole area size bins exposes consistent failure modes and confirms the value of geometric disparity cues on challenging asphalt textures.

### Error Breakdown by Pothole Size Bin

![Error Distribution by Pothole Size Bin](results/nb05_error_by_size_bin.png)

### Qualitative Predictions (Best, Median & Worst Cases)

| Best Case | Median Case | Worst Case |
| :---: | :---: | :---: |
| ![Best Case Error Analysis](results/nb05_error_best.png) | ![Median Case Error Analysis](results/nb05_error_mid.png) | ![Worst Case Error Analysis](results/nb05_error_worst.png) |

**Key Takeaways:**
- From-scratch baselines (`SimpleCNN_Scratch`, `UNet_Scratch`) achieve high recall (`0.81`–`0.82`) only by over-predicting asphalt background (low precision: `0.54`–`0.57`).
- Fine-tuning ImageNet encoders dramatically cuts false positives and lowers variance.
- Adding `TDisp_G` stereo disparity (`NB 04`) resolves shadow and wet-surface ambiguities, producing the sharpest boundaries across small and medium potholes.

---

## 7. External Model Comparison & Domain Shift Analysis (YOLOv8s-seg)

To contrast **domain-specific semantic segmentation** against a widely used **off-the-shelf instance segmentation** detector, we integrated [`keremberke/yolov8s-pothole-segmentation`](https://huggingface.co/keremberke/yolov8s-pothole-segmentation) (`YOLOv8s-seg`, `11.78M` params, `mAP@0.5 mask ≈ 0.928` on its source benchmark), exported to `yolov8s_pothole_segmentation.onnx` (`45.2 MB`, `opset 17`, `640×640`), and decoded using **pure NumPy + Pillow** (no PyTorch or Ultralytics required at runtime).

### Pothole-600 Test Preset Sanity Check (Verified Against Ultralytics)

| Sample (`testing/rgb/`) | GT Area | `YOLOv8s-seg` Boxes (`conf ≥ 0.25`) | `ONNX` Max Score | Interpretation |
| --- | :---: | :---: | :---: | --- |
| `0025.png` | `2.25%` | `1` (`2.30%` area) | `0.6041` | Accurate hit matching GT area closely |
| `0095.png` | `5.74%` | `0` | `0.0277` | Missed (domain shift) |
| `0078.png` | `8.81%` | `0` | `0.0542` | Missed (domain shift) |
| `0139.png` | `15.32%` | `0` | `0.0386` | Missed (vs. `DeepLabV3+ 13.04%`, `U-Net 4-Ch 12.80%`) |
| `0165.png` | `33.67%` | `0` | `0.0401` | Missed (domain shift) |

### Multi-Model Comparison on Real-World YouTube Road Clips

| Clip | Orientation & Size | Duration | `DeepLabV3+` Peak Coverage | `YOLOv8s-seg` Peak Coverage |
| --- | --- | :---: | :---: | :---: |
| **Rangoon Road** | Landscape `640×360` | `40.2s` | `18.19%` (`4.94 MB`) | `17.67%` (`3.15 MB`) |
| **Severe Pothole Road** | Landscape `854×480` | `28.4s` | `21.46%` (`12.38 MB`) | `42.03%` (`8.34 MB`) |
| **Mumbai–Ahmedabad Hwy** | Portrait `480×854` | `8.3s` | `20.47%` (`2.05 MB`) | `61.91%` (`1.63 MB`) |

> **Insight:** Off-the-shelf `YOLOv8s-seg` detects potholes aggressively on general street/dashcam footage (matching its training domain), yet misses 4 of 5 overhead stereo-rig Pothole-600 presets. Meanwhile, our domain-adapted `DeepLabV3+` and `U-Net 4-Ch` models deliver balanced precision/recall across Pothole-600 and stable contours on real-world clips—demonstrating **why domain-specific fine-tuning matters**.

---

## 8. Production Deployment Architecture & ONNX Performance

```mermaid
flowchart LR
    U["User Browser\n(Desktop & Mobile)"] -->|"HTTPS"| V["Vercel\nNext.js 15 + Tailwind v4\n(frontend/)"]
    V -->|"Static Assets"| A["Pre-bundled Videos\n& 6 Pothole-600 Presets"]
    V -->|"REST + Multipart\n(CORS *)"| HF["Hugging Face Spaces\nFastAPI + Gradio ZeroGPU\n(backend/app.py)"]
    HF -->|"Auto-download\nat startup"| HUB["HF Model Hub\nlatief18/pothole600-onnx-segmentation\n(3 ONNX Models)"]
    HF -->|"CPUExecutionProvider"| ORT["ONNX Runtime\nNumPy + Pillow Decode"]
```

### 8.1 ONNX Runtime Speedup Summary

| Deployed Model | ONNX File | Size | Input Tensor | PyTorch CPU | ONNX CPU | Speedup |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `DeepLabV3P_EffNetB2_RGB` | `deeplab_effb2_rgb.onnx` | `31.08 MB` | `1 × 3 × 384 × 384` | `606.06 ms` | **`157.86 ms`** | **`3.8×`** |
| `UNet_ResNet34_4Ch_RGB_TDispG` | `unet_resnet34_4ch.onnx` | `93.23 MB` | `1 × 4 × 384 × 384` | `4107.44 ms` | **`268.09 ms`** | **`15.3×`** |
| `YOLOv8s_Seg_External` | `yolov8s_pothole_segmentation.onnx` | `45.2 MB` | `1 × 3 × 640 × 640` | — | **`590.17 ms`** | Pure NumPy/PIL |

> Live cloud latency check on Hugging Face Spaces (`POST /predict/rgb`, `0139.png`): **`476.36 ms`**, returning `200 OK`, `coverage_pct: 13.04%`, `severity: Severe`.

### 8.2 API Reference & cURL Examples

Base URL (production): `https://latief18-roadscan-pothole600-api.hf.space`

```bash
# 1. Health check
curl https://latief18-roadscan-pothole600-api.hf.space/health

# 2. DeepLabV3+ RGB semantic segmentation
curl -X POST https://latief18-roadscan-pothole600-api.hf.space/predict/rgb \
  -F "file=@frontend/public/samples/rgb/0139.png" \
  -F "threshold=0.5"

# 3. U-Net ResNet-34 4-Channel multimodal segmentation (RGB + optional TDisp_G)
curl -X POST https://latief18-roadscan-pothole600-api.hf.space/predict/multimodal \
  -F "rgb_file=@frontend/public/samples/rgb/0139.png" \
  -F "tdisp_file=@frontend/public/samples/tdisp/0139.png" \
  -F "threshold=0.5"

# 4. External YOLOv8s-seg instance segmentation
curl -X POST https://latief18-roadscan-pothole600-api.hf.space/predict/yolov8 \
  -F "file=@frontend/public/samples/rgb/0025.png" \
  -F "threshold=0.25"
```

Every prediction endpoint returns structured JSON containing `model`, `latency_ms`, `threshold`, `metrics` (`pothole_pixels`, `total_pixels`, `coverage_pct`, `max_confidence`, `mean_confidence`, `severity`, `width`, `height`), `overlay_png_base64`, `mask_png_base64`, and `instance_count` (for YOLOv8s-seg).

---

## 9. Web Platform Features (Desktop & Mobile)

Designed with a restrained **industrial road-inspection telemetry** UI (neutral light palette, signal-red defect overlay for semantic models, amber bounding boxes for YOLOv8s-seg, `Plus Jakarta Sans` + `JetBrains Mono`, `tabular-nums`, sticky top bar on Desktop and fixed bottom navigation bar on Mobile):

1. **Image Lab**
   - Switch between **`DeepLabV3+ (RGB)`**, **`U-Net 4-Ch (+TDisp_G)`**, and **`YOLOv8s-seg (External)`**.
   - Drag-and-drop upload or native **mobile camera capture** (`capture="environment"`).
   - **6 one-click Pothole-600 test presets** (`0025.png`–`0165.png`) with automatic `TDisp_G` pairing.
   - Touch- and mouse-friendly **draggable Before/After comparison slider**, plus `Overlay`, `Mask`, `Original`, and `Ground Truth` views.
   - **In-browser live verification:** computes pixel-level `IoU`, `Dice (F1)`, `Precision`, and `Recall` against official ground-truth masks directly inside the browser canvas.
   - Adjustable probability threshold (`0.10`–`0.90`) and one-click PNG overlay export.

2. **Video Inspector**
   - Pre-bundled selector for **3 road pothole clips** (landscape & portrait).
   - **Seamless playback model switcher** (`DeepLabV3+` vs. `YOLOv8s-seg`) preserving exact timestamp and play/pause state.
   - `AI Overlay`, `Original`, and `Side-by-Side` viewing modes.
   - Interactive **SVG damage-coverage timeline sparkline** (click anywhere to seek) with Minor/Severe reference lines and full-clip severity distribution bar.
   - **Live `Analyze Frame` button:** captures the current video frame onto a canvas and runs live ONNX inference using any of the 3 models (`DeepLabV3+`, `YOLOv8s-seg`, or `U-Net 4-Ch (0-TDisp)`).

3. **Benchmarks**
   - Interactive horizontal metric bar chart (`Test IoU`, `Dice`, `Precision`, `Recall`).
   - Sortable 8-model NB 05 metrics table.
   - ONNX CPU speedup cards and UTY academic team credits.

---

## 10. Repository Structure

```text
roadscan-pothole600/
├── frontend/                              # Next.js 15 + Tailwind CSS v4 (Vercel Root Directory)
│   ├── public/
│   │   ├── demo/                          # 3 pre-bundled clips (raw, DeepLabV3+, YOLOv8s-seg, JSON)
│   │   └── samples/                       # 6 Pothole-600 test triplets (rgb, tdisp, label)
│   └── src/
│       ├── app/                           # layout.tsx, globals.css, page.tsx
│       ├── components/                    # RoadScanApp, ImageLab, CompareSlider, VideoInspector, BenchmarksView
│       └── lib/                           # api.ts, data.ts, metrics.ts, types.ts
├── backend/                               # FastAPI + ONNX Runtime + Gradio ZeroGPU entrypoint
│   ├── app.py                             # API routes (/health, /predict/*), pure NumPy YOLOv8 decoder
│   ├── requirements.txt                   # Lightweight CPU dependencies (no PyTorch/Ultralytics)
│   ├── Dockerfile                         # Optional Docker deployment template (port 7860)
│   ├── .dockerignore
│   └── README.md                          # Hugging Face Spaces YAML metadata (sdk: gradio)
├── scripts/                               # Offline processing & export utilities
│   ├── export_to_onnx.py                  # Export PyTorch checkpoints to ONNX
│   ├── prepare_test_samples.py            # Curate 6 Pothole-600 test triplets
│   ├── process_video_demo.py              # Batch DeepLabV3+ H.264 video + telemetry pipeline
│   ├── process_video_yolov8.py            # Batch YOLOv8s-seg H.264 video + telemetry pipeline
│   └── build_en_diagrams.py               # Generate English draw.io & monochrome PNG diagrams
├── notebooks/                             # 7 executed research notebooks (NB 00 – NB 06)
│   ├── 00_EDA_Pothole600_Comprehensive.ipynb
│   ├── 01-baseline-cnn-scratch.ipynb
│   ├── 02-unet-resnet34-rgb.ipynb
│   ├── 03-deeplabv3p-effnetb2.ipynb
│   ├── 04-multimodal-rgb-tdisp.ipynb
│   ├── 05-test-comparison-erroranalysis.ipynb
│   └── 06-colab-reproducibility-master.ipynb
├── results/                               # NB 05 benchmark CSV & 6 high-res PNG charts
├── docs/
│   ├── diagrams/
│   │   ├── Architecture_Methodology_Pothole600_EN.drawio
│   │   ├── Diagram_Arsitektur_Metodologi_Pothole600.drawio
│   │   └── en/                            # 6 rendered monochrome PNG diagrams for README
│   ├── presentation/                      # Final presentation (PDF & PPTX)
│   ├── references/                        # Verified APA 7th edition bibliography (.txt)
│   └── report/                            # Final academic report (PDF)
├── .gitignore                             # Excludes .pth, .onnx, .pt, raw input videos, node_modules
├── LICENSE                                # MIT License
└── README.md
```

---

## 11. Local Quick-Start Guide

### Prerequisites
- Python `3.10+`
- Node.js `20+` and `npm`

### 1. Start the Backend (`FastAPI + ONNX Runtime`)
The backend automatically downloads the three `.onnx` models from Hugging Face Hub on first startup if `backend/models/` is empty.

```bash
cd backend
pip install -r requirements.txt
python app.py
```
Backend runs at `http://0.0.0.0:7860` (verify at `http://localhost:7860/health`).

### 2. Start the Frontend (`Next.js 15`)

```bash
cd frontend
npm install
cp .env.local.example .env.local   # Optional: set NEXT_PUBLIC_API_URL for custom backend
npm run dev
```
Open `http://localhost:3000` on your laptop. When `NEXT_PUBLIC_API_URL` is unset, `src/lib/api.ts` automatically resolves the backend to `http://<current-hostname>:7860`, enabling instant testing from mobile phones on the same Wi-Fi network (e.g., `http://192.168.1.x:3000`).

### 3. Re-generate Diagrams (Optional)
```bash
python scripts/build_en_diagrams.py
```

---

## 12. Notebooks, Report & Presentation Artifacts

| Artifact | Link | Description |
| --- | --- | --- |
| **NB 00 — EDA** | [`00_EDA_Pothole600_Comprehensive.ipynb`](notebooks/00_EDA_Pothole600_Comprehensive.ipynb) | Integrity audit (MD5, dHash), pixel balance, `TDisp_G` statistics |
| **NB 01 — Baselines** | [`01-baseline-cnn-scratch.ipynb`](notebooks/01-baseline-cnn-scratch.ipynb) | `SimpleCNN_Scratch` & `UNet_Scratch` |
| **NB 02 — Transfer RGB** | [`02-unet-resnet34-rgb.ipynb`](notebooks/02-unet-resnet34-rgb.ipynb) | `U-Net ResNet-34` (Frozen vs. Fine-Tuning) |
| **NB 03 — DeepLabV3+** | [`03-deeplabv3p-effnetb2.ipynb`](notebooks/03-deeplabv3p-effnetb2.ipynb) | `DeepLabV3+ EfficientNet-B2` (`8.64M` params) |
| **NB 04 — Multimodal** | [`04-multimodal-rgb-tdisp.ipynb`](notebooks/04-multimodal-rgb-tdisp.ipynb) | 4-Channel `U-Net ResNet-34` (`RGB + TDisp_G`) |
| **NB 05 — Evaluation** | [`05-test-comparison-erroranalysis.ipynb`](notebooks/05-test-comparison-erroranalysis.ipynb) | Unified 180-image test benchmark, ensembles & error analysis |
| **NB 06 — Reproducibility** | [`06-colab-reproducibility-master.ipynb`](notebooks/06-colab-reproducibility-master.ipynb) | End-to-end rerun verification (`SEED = 42`) |
| **Final Report (PDF)** | [`Laporan_Kelompok_6_Tugas_CPMK_3.pdf`](docs/report/Laporan_Kelompok_6_Tugas_CPMK_3.pdf) | Complete academic report (Indonesian, `0.90 MB`) |
| **Presentation (PDF)** | [`PPT_Kelompok_6_Tugas_CPMK_3.pdf`](docs/presentation/PPT_Kelompok_6_Tugas_CPMK_3.pdf) | Final slide deck (`3.31 MB`, viewable in browser) |
| **Presentation (PPTX)** | [`PPT_Kelompok_6_Tugas_CPMK_3.pptx`](docs/presentation/PPT_Kelompok_6_Tugas_CPMK_3.pptx) | Editable PowerPoint deck (`9.11 MB`) |
| **Diagrams (Draw.io EN)** | [`Architecture_Methodology_Pothole600_EN.drawio`](docs/diagrams/Architecture_Methodology_Pothole600_EN.drawio) | Editable 6-sheet English monochrome diagram source |
| **NB 05 Summary CSV** | [`nb05_all_models_comparison.csv`](results/nb05_all_models_comparison.csv) | Exact quantitative benchmark scores |
| **Reference List (TXT)** | [`Rekomendasi_Jurnal_APA_Pothole600.txt`](docs/references/Rekomendasi_Jurnal_APA_Pothole600.txt) | Verified APA 7th edition citations & DOIs |

---

## 13. References (APA 7th Edition)

1. Fan, R., Wang, H., Bocus, M. J., & Liu, M. (2020). We learn better road pothole detection: From attention aggregation to adversarial domain adaptation. In A. Bartoli & A. Fusiello (Eds.), *Computer Vision – ECCV 2020 Workshops* (pp. 285–300). Springer. https://doi.org/10.1007/978-3-030-66823-5_17
2. Fan, R., Ozgunalp, U., Hosking, B., Liu, M., & Pitas, I. (2020). Pothole detection based on disparity transformation and road surface modeling. *IEEE Transactions on Image Processing*, 29, 897–908. https://doi.org/10.1109/TIP.2019.2933750
3. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. In N. Navab, J. Hornegger, W. M. Wells, & A. F. Frangi (Eds.), *Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015* (pp. 234–241). Springer. https://doi.org/10.1007/978-3-319-24574-4_28
4. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). IEEE. https://doi.org/10.1109/CVPR.2016.90
5. Chen, L.-C., Zhu, Y., Papandreou, G., Schroff, F., & Adam, H. (2018). Encoder-decoder with atrous separable convolution for semantic image segmentation. In *Proceedings of the European Conference on Computer Vision (ECCV)* (pp. 801–818). Springer. https://doi.org/10.48550/arXiv.1802.02611
6. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning (ICML)*, PMLR 97 (pp. 6105–6114). https://proceedings.mlr.press/v97/tan19a.html
7. Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)* (pp. 2980–2988). IEEE. https://doi.org/10.1109/ICCV.2017.324
8. Keremberke. (2023). *YOLOv8s Pothole Segmentation* [Pretrained model weights]. Hugging Face Hub. https://huggingface.co/keremberke/yolov8s-pothole-segmentation

---

## 14. Contributors & Academic Attribution

**Program Studi Sains Data · Fakultas Sains & Teknologi**  
**Universitas Teknologi Yogyakarta (2026)** — *Convolutional Neural Network (Group 6)*

| Name | Student ID (NPM) |
| --- | :---: |
| Kesya Anantha Rammang | `5231811016` |
| Maulan Ahmad Muhaimin | `5231811017` |
| Lathif Ramadhan | `5231811022` |
| Rahma Fieka Januarni | `52318110023` |

---

## 15. License

This project is released under the [MIT License](LICENSE). Third-party datasets (`Pothole-600`) and external pretrained weights (`keremberke/yolov8s-pothole-segmentation`) remain subject to their respective original licenses.
