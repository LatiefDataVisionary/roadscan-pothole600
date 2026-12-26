<div align="center">

<img src="docs/assets/roadscan_cover.jpeg" alt="RoadScan Pothole-600 Hero Banner" width="100%" />

# RoadScan

**Pixel-level road pothole segmentation on Pothole-600, served live with ONNX Runtime**

[![Live App](https://img.shields.io/badge/LIVE_DEMO-VERCEL-0A0A0A?style=for-the-badge&logo=vercel&logoColor=white)](https://roadscan-pothole600.vercel.app)
[![API Health](https://img.shields.io/badge/API-HF_SPACES-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000000)](https://latief18-roadscan-pothole600-api.hf.space/health)
[![Model Hub](https://img.shields.io/badge/WEIGHTS-ONNX_HUB-18181B?style=for-the-badge&logo=onnx&logoColor=white)](https://huggingface.co/latief18/pothole600-onnx-segmentation)
[![License](https://img.shields.io/badge/LICENSE-MIT-DC2626?style=for-the-badge)](LICENSE)

[![Next.js](https://img.shields.io/badge/Next.js_15-000000?style=flat-square&logo=next.js&logoColor=white)](https://nextjs.org/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_v4-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-18181B?style=flat-square&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Python](https://img.shields.io/badge/Python_3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)

<br/>

**[Open Web App](https://roadscan-pothole600.vercel.app)** · **[Inspect API](https://latief18-roadscan-pothole600-api.hf.space/health)** · **[Download ONNX Weights](https://huggingface.co/latief18/pothole600-onnx-segmentation)** · **[Read Final Report (PDF)](docs/report/Laporan_Kelompok_6_Tugas_CPMK_3.pdf)** · **[View Slides (PDF)](docs/presentation/PPT_Kelompok_6_Tugas_CPMK_3.pdf)**

</div>

---

<div align="center">

| Best Single Model | Best Ensemble | ONNX CPU Speedup | Dataset Split |
| :---: | :---: | :---: | :---: |
| **`0.7953`** IoU | **`0.7972`** IoU | **`3.8x to 15.3x`** | **`240 / 180 / 180`** |
| `UNet_ResNet34_4Ch` | `Ensemble_Weighted_Top3` | vs. PyTorch CPU | 600 stereo triplets |

</div>

---

## Abstract

Detecting road potholes from a forward-facing camera gets tricky fast. Training sets are small, damaged pixels occupy only a tiny fraction of each frame, and wet asphalt, tree shadows, or dark patches regularly look like holes in plain RGB images.

In this project we benchmark six Convolutional Neural Network (CNN) architectures and two soft-voting ensembles on the official **Pothole-600** dataset (`240` training, `180` validation, and `180` testing triplets resized to `384x384`, fixed seed `42`). Starting from scratch baselines (`SimpleCNN_Scratch` and `UNet_Scratch`), we step through ImageNet transfer learning (`UNet_ResNet34` frozen vs. fine-tuned, plus `DeepLabV3P_EffNetB2`), and then fuse transformed stereo disparity (`TDisp_G`) as a fourth input channel in `UNet_ResNet34_4Ch_RGB_TDispG`. Adding geometric depth information raises single-model Test IoU from **`0.7183`** to **`0.7953`** (Dice **`0.8798`**, Precision **`0.9031`**, Recall **`0.8853`**). Weighted soft-voting across the top three models reaches **`0.7972`** IoU (Dice **`0.8808`**).

To test these models beyond static notebooks, we exported the top RGB and 4-channel checkpoints to ONNX, added an external **YOLOv8s-seg** detector for direct comparison, and shipped **RoadScan**. The web platform pairs a **Next.js 15** frontend on Vercel with a **FastAPI + Gradio ZeroGPU** inference service on Hugging Face Spaces. Users can upload road photos, capture from a phone camera, compare predictions against official Pothole-600 masks inside the browser, and scrub through three pre-rendered dashcam clips with synced telemetry.

---

## Table of Contents

- [Abstract](#abstract)
- [1. Research Workflow](#1-research-workflow)
- [2. Dataset and Split Structure](#2-dataset-and-split-structure)
- [3. Model Architectures](#3-model-architectures)
  - [3.1 Baselines from Scratch (NB 01)](#31-baselines-from-scratch-nb-01)
  - [3.2 Transfer Learning RGB Models (NB 02 and NB 03)](#32-transfer-learning-rgb-models-nb-02-and-nb-03)
  - [3.3 Multimodal 4-Channel Fusion (NB 04)](#33-multimodal-4-channel-fusion-nb-04)
  - [3.4 Weighted Soft-Voting Ensemble (NB 05)](#34-weighted-soft-voting-ensemble-nb-05)
- [4. Benchmark Results (NB 05)](#4-benchmark-results-nb-05)
- [5. Error Analysis](#5-error-analysis)
- [6. External Comparison and Domain Shift (YOLOv8s-seg)](#6-external-comparison-and-domain-shift-yolov8s-seg)
- [7. Deployment Architecture and ONNX Runtime](#7-deployment-architecture-and-onnx-runtime)
- [8. Web Application Features](#8-web-application-features)
- [9. Repository Layout](#9-repository-layout)
- [10. Running Locally](#10-running-locally)
- [11. Notebooks, Report, and Slides](#11-notebooks-report-and-slides)
- [12. References](#12-references)
- [13. Team and Course Info](#13-team-and-course-info)
- [14. License](#14-license)

---

## 1. Research Workflow

Four team members ran parallel modeling tracks (`NB 01` through `NB 04`) after sharing a single exploratory audit (`NB 00`). Every trained checkpoint was later scored under identical test rules inside `NB 05`, then rerun end-to-end with `SEED = 42` inside `NB 06` to verify reproducibility and measure inference latency.

<p align="center">
  <img src="docs/diagrams/en/01_research_methodology.png" alt="End-to-End Research Methodology" width="96%" />
</p>

<p align="center">
  <sub>Editable diagram sources (all 6 sheets) are available in <a href="docs/diagrams/Architecture_Methodology_Pothole600_EN.drawio">English (.drawio)</a> and <a href="docs/diagrams/Diagram_Arsitektur_Metodologi_Pothole600.drawio">Indonesian (.drawio)</a>.</sub>
</p>

1. **Exploratory audit (`NB 00`).** Checked for exact duplicates via MD5, measured perceptual distance across splits with dHash to rule out data leakage, quantified pixel imbalance, and recorded training-only normalization stats for `TDisp_G`.
2. **Preprocessing.** Resized every frame to `384x384`. RGB channels use standard ImageNet stats (`mean [0.485, 0.456, 0.406]`, `std [0.229, 0.224, 0.225]`). Disparity maps use training-split stats (`mean 0.26572`, `std 0.29975`).
3. **Training tracks (`NB 01` to `NB 04`).** Applied `Albumentations` augmentations and early stopping across scratch models, frozen and fine-tuned encoders, dilated convolutions (`ASPP`), and 4-channel input fusion.
4. **Unified testing (`NB 05`).** Evaluated all six models plus two soft-voting ensembles on the exact same `180` test images at threshold `0.50`, tracking `IoU`, `Dice`, `Precision`, `Recall`, per-image variance, and size-bin failures.
5. **Verification and serving (`NB 06` and RoadScan).** Confirmed deterministic reproduction, exported top checkpoints to ONNX, benchmarked against `YOLOv8s-seg`, and deployed online.

---

## 2. Dataset and Split Structure

All experiments use the official **Pothole-600** release by Fan et al. (2020a). It holds **600 aligned triplets** (`1,800` PNG files). Each sample pairs an RGB road frame (`rgb/`), a transformed stereo disparity map (`tdisp/`) encoding road geometry, and a binary pixel mask (`label/`).

<p align="center">
  <img src="docs/diagrams/en/06_dataset_directory_structure.png" alt="Pothole-600 Directory Structure" width="84%" />
</p>

| Split | Triplets | Share | PNG Files | Role |
| --- | :---: | :---: | :---: | --- |
| `training/` | `240` | `40%` | `720` | Optimization and data augmentation |
| `validation/` | `180` | `30%` | `540` | Model selection and early stopping |
| `testing/` | `180` | `30%` | `540` | Held-out final benchmark (`NB 05`) |
| **Total** | **`600`** | **`100%`** | **`1,800`** | Official release |

The raw archive (`~213 MB`) stays outside Git. Download it from the [Pothole-600 dataset page](https://sites.google.com/view/pothole-600/dataset) or [`large-road-damage-datalake/pothole600-segmentation`](https://github.com/large-road-damage-datalake/pothole600-segmentation). Six representative test triplets live in [`frontend/public/samples/`](frontend/public/samples/) so visitors can verify live predictions directly in the web app.

---

## 3. Model Architectures

### 3.1 Baselines from Scratch (NB 01)

Two randomly initialized networks establish the floor on `240` training images and isolate how much skip connections help boundary recovery.

<p align="center">
  <img src="docs/diagrams/en/02_baseline_cnn_unet_scratch.png" alt="Baseline Architectures from Scratch" width="94%" />
</p>

- **`SimpleCNN_Scratch` (`0.56M` params).** Four `Conv 3x3 + BN + ReLU + MaxPool` encoder blocks (`32 -> 64 -> 128 -> 256`) followed by transposed convolutions with no skip connections.
- **`UNet_Scratch` (`7.76M` params).** Symmetric encoder-decoder with a `512`-channel bottleneck (`24x24`) and concatenated skip pathways across all four scales.

### 3.2 Transfer Learning RGB Models (NB 02 and NB 03)

With only `240` training frames, ImageNet pretraining pays off immediately. Both models below consume standard 3-channel RGB (`3x384x384`).

<p align="center">
  <img src="docs/diagrams/en/03_unet_resnet34_deeplabv3p.png" alt="Transfer Learning RGB Architectures" width="94%" />
</p>

- **`U-Net ResNet-34` (`24.44M` params, NB 02).** Unfreezing the encoder pushes Test IoU from **`0.5781`** (frozen) to **`0.7183`** (fine-tuned), a gain of **`+0.1402` IoU**.
- **`DeepLabV3+ EfficientNet-B2` (`8.64M` params, NB 03).** Pairs an `MBConv` backbone with Atrous Spatial Pyramid Pooling (`ASPP`). It reaches **`0.7289` IoU** with `2.8x` fewer parameters than ResNet-34 and records the lowest per-image variance (`±0.1159`) in the whole study.

### 3.3 Multimodal 4-Channel Fusion (NB 04)

Dark shadows and standing water routinely fool RGB-only networks. `NB 04` stacks normalized `TDisp_G` disparity right onto the input tensor (`4x384x384`).

<p align="center">
  <img src="docs/diagrams/en/04_multimodal_4ch_rgb_tdispg.png" alt="Multimodal 4-Channel Architecture" width="96%" />
</p>

- **Weight adaptation.** The first convolution (`conv1`) in ResNet-34 expands from `3` to `4` channels. Channels `1` to `3` copy pretrained ImageNet RGB filters, while channel `4` starts from the channel-wise mean of those RGB filters.
- **Loss and schedule.** Trained with combined `Focal-Dice Loss` and cosine learning-rate decay to handle rare pothole pixels alongside region overlap.
- **Result.** Single-model Test IoU jumps from **`0.7183`** to **`0.7953`** (`+0.0770` IoU, `+10.7%` relative), lifting Precision from `0.8486` to **`0.9031`**.

### 3.4 Weighted Soft-Voting Ensemble (NB 05)

Blending pixel probability maps from our three strongest distinct models before applying the `0.50` threshold trims residual edge noise.

<p align="center">
  <img src="docs/diagrams/en/05_soft_voting_ensemble_top3.png" alt="Weighted Soft-Voting Ensemble" width="94%" />
</p>

$$\mathbf{P}_{\text{ens}} = 0.25\,\mathbf{P}_1 + 0.25\,\mathbf{P}_2 + 0.50\,\mathbf{P}_3$$

Here $\mathbf{P}_1$ is `UNet_ResNet34_FineTune`, $\mathbf{P}_2$ is `DeepLabV3P_EffNetB2`, and $\mathbf{P}_3$ is `UNet_ResNet34_4Ch_RGB_TDispG`. Weighted voting edges out the best single model at **`0.7972` IoU** and **`0.8808` Dice**.

---

## 4. Benchmark Results (NB 05)

All scores below come directly from [`results/nb05_all_models_comparison.csv`](results/nb05_all_models_comparison.csv) on the held-out `180`-image test split (threshold `0.50`). Rows marked with a star (`★`) are deployed live in **RoadScan**.

| Rank | Model or Scheme | Track | Params (M) | Test IoU | Test Dice | Precision | Recall | Std IoU | PyTorch CPU (ms) |
| :---: | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`Ensemble_Weighted_Top3`** | `05_Ensemble` | `57.52` | **`0.7972`** | **`0.8808`** | **`0.9077`** | `0.8817` | `0.1243` | n/a |
| 2 | **`UNet_ResNet34_4Ch_RGB_TDispG`** ★ | `04_Multimodal` | `24.44` | **`0.7953`** | **`0.8798`** | `0.9031` | **`0.8853`** | `0.1234` | `4107.44` |
| 3 | `Ensemble_Equal_Top3` | `05_Ensemble` | `57.52` | `0.7811` | `0.8697` | `0.9004` | `0.8687` | `0.1323` | n/a |
| 4 | **`DeepLabV3P_EffNetB2`** ★ | `03_DeepLabV3P` | `8.64` | `0.7289` | `0.8373` | `0.8716` | `0.8307` | **`0.1159`** | `606.06` |
| 5 | `UNet_ResNet34_FineTune` | `02_UNet_ResNet34` | `24.44` | `0.7183` | `0.8205` | `0.8486` | `0.8439` | `0.1760` | `662.68` |
| 6 | `UNet_ResNet34_Frozen` | `02_UNet_ResNet34` | `24.44` | `0.5781` | `0.7051` | `0.7100` | `0.8190` | `0.2117` | `675.35` |
| 7 | `UNet_Scratch` | `01_Baseline` | `7.76` | `0.4588` | `0.5915` | `0.5684` | `0.8107` | `0.2276` | `709.21` |
| 8 | `SimpleCNN_Scratch` | `01_Baseline` | `0.56` | `0.4273` | `0.5479` | `0.5408` | `0.8212` | `0.2561` | `238.75` |

<p align="center">
  <img src="results/nb05_model_comparison.png" alt="NB 05 Model Comparison Chart" width="95%" />
</p>

<p align="center">
  <img src="results/nb05_training_curves.png" alt="Training Curves Across NB 01 to NB 04" width="95%" />
</p>

---

## 5. Error Analysis

Grouping per-image IoU by pothole area reveals where RGB models drift and why stereo depth stabilizes predictions.

<p align="center">
  <img src="results/nb05_error_by_size_bin.png" alt="Error Breakdown by Size Bin" width="90%" />
</p>

| Best Case | Median Case | Worst Case |
| :---: | :---: | :---: |
| ![Best Case](results/nb05_error_best.png) | ![Median Case](results/nb05_error_mid.png) | ![Worst Case](results/nb05_error_worst.png) |

**What stands out**
- Scratch baselines score decent Recall (`0.81` to `0.82`) mostly by flooding predictions over surrounding asphalt, dragging Precision down to `0.54` and `0.57`.
- Fine-tuning pretrained backbones cuts false positives sharply and tightens IoU spread across the test split.
- Adding `TDisp_G` removes shadow and glare confusion, keeping pothole edges crisp even on weathered patches.

---

## 6. External Comparison and Domain Shift (YOLOv8s-seg)

To compare our semantic segmentation networks against a popular off-the-shelf instance detector, we converted [`keremberke/yolov8s-pothole-segmentation`](https://huggingface.co/keremberke/yolov8s-pothole-segmentation) (`11.78M` params) into `yolov8s_pothole_segmentation.onnx` (`45.2 MB`, `opset 17`, `640x640`). Post-processing (letterbox, NMS, and prototype mask decoding) runs in pure NumPy and Pillow with zero PyTorch or Ultralytics dependency inside the deployed API.

### Check on Pothole-600 Test Presets (Confirmed Against Ultralytics)

| Sample (`testing/rgb/`) | GT Area | `YOLOv8s-seg` Boxes (`conf >= 0.25`) | ONNX Max Score | Outcome |
| --- | :---: | :---: | :---: | --- |
| `0025.png` | `2.25%` | `1` (`2.30%` area) | `0.6041` | Clean hit matching ground truth |
| `0095.png` | `5.74%` | `0` | `0.0277` | Missed (domain shift) |
| `0078.png` | `8.81%` | `0` | `0.0542` | Missed (domain shift) |
| `0139.png` | `15.32%` | `0` | `0.0386` | Missed (`DeepLabV3+ 13.04%`, `U-Net 4-Ch 12.80%`) |
| `0165.png` | `33.67%` | `0` | `0.0401` | Missed (domain shift) |

### Behavior on Real-World Dashcam Clips

| Clip | Format | Length | `DeepLabV3+` Peak | `U-Net 4-Ch (0-TDisp)` Peak | `YOLOv8s-seg` Peak |
| --- | --- | :---: | :---: | :---: | :---: |
| **Rangoon Road** | Landscape `640x360` | `40.2s` | `18.19%` (`4.94 MB`) | `3.20%` (`3.61 MB`, mean `1.10%`) | `17.67%` (`3.15 MB`) |
| **Severe Pothole Road** | Landscape `854x480` | `28.4s` | `21.46%` (`12.38 MB`) | `2.47%` (`9.28 MB`, mean `0.58%`) | `42.03%` (`8.34 MB`) |
| **Mumbai-Ahmedabad Hwy** | Portrait `480x854` | `8.3s` | `20.47%` (`2.05 MB`) | `4.08%` (`1.70 MB`, mean `0.76%`) | `61.91%` (`1.63 MB`) |

Off-the-shelf `YOLOv8s-seg` fires strongly on wide street-level clips that resemble its training set, yet misses four out of five overhead stereo-rig Pothole-600 presets. Meanwhile, running `UNet_ResNet34_4Ch_RGB_TDispG` on monocular videos with a zero-padded fourth channel drops peak coverage sharply (`2.47%` to `4.08%` compared with `18.19%` to `21.46%` from RGB-only `DeepLabV3+`). That drop confirms how heavily the 4-channel model relies on real stereo disparity cues, which is why **RoadScan** pairs `DeepLabV3+` with standard phone photos and reserves `U-Net 4-Ch` for paired `RGB + TDisp_G` inputs.

---

## 7. Deployment Architecture and ONNX Runtime

```mermaid
flowchart LR
    U["Browser\nDesktop and Mobile"] -->|HTTPS| V["Vercel\nNext.js 15 + Tailwind v4"]
    V -->|Static| A["3 Road Video Clips\n6 Test Triplets"]
    V -->|REST Multipart| HF["Hugging Face Spaces\nFastAPI + Gradio ZeroGPU"]
    HF -->|Startup Fetch| HUB["HF Model Hub\n3 ONNX Checkpoints"]
    HF -->|CPU Execution| ORT["ONNX Runtime\nNumPy + Pillow Decode"]
```

| Model | ONNX File | Size | Input Shape | PyTorch CPU | ONNX CPU | Speedup |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `DeepLabV3P_EffNetB2_RGB` | `deeplab_effb2_rgb.onnx` | `31.08 MB` | `1x3x384x384` | `606.06 ms` | **`157.86 ms`** | **`3.8x`** |
| `UNet_ResNet34_4Ch_RGB_TDispG` | `unet_resnet34_4ch.onnx` | `93.23 MB` | `1x4x384x384` | `4107.44 ms` | **`268.09 ms`** | **`15.3x`** |
| `YOLOv8s_Seg_External` | `yolov8s_pothole_segmentation.onnx` | `45.2 MB` | `1x3x640x640` | n/a | **`590.17 ms`** | Pure NumPy/PIL |

Live cloud verification on Hugging Face Spaces (`POST /predict/rgb`, sample `0139.png`) returned `200 OK` in **`476.36 ms`** (`13.04%` coverage, `Severe`).

<details>
<summary><b>Expand API endpoints and cURL examples</b></summary>

<br/>

Base URL is `https://latief18-roadscan-pothole600-api.hf.space`.

```bash
# Health check
curl https://latief18-roadscan-pothole600-api.hf.space/health

# DeepLabV3+ RGB semantic segmentation
curl -X POST https://latief18-roadscan-pothole600-api.hf.space/predict/rgb \
  -F "file=@frontend/public/samples/rgb/0139.png" \
  -F "threshold=0.5"

# U-Net ResNet-34 4-channel multimodal segmentation (tdisp_file is optional)
curl -X POST https://latief18-roadscan-pothole600-api.hf.space/predict/multimodal \
  -F "rgb_file=@frontend/public/samples/rgb/0139.png" \
  -F "tdisp_file=@frontend/public/samples/tdisp/0139.png" \
  -F "threshold=0.5"

# External YOLOv8s-seg instance segmentation
curl -X POST https://latief18-roadscan-pothole600-api.hf.space/predict/yolov8 \
  -F "file=@frontend/public/samples/rgb/0025.png" \
  -F "threshold=0.25"
```

Responses return `model`, `latency_ms`, `threshold`, `metrics` (`pothole_pixels`, `total_pixels`, `coverage_pct`, `max_confidence`, `mean_confidence`, `severity`, `width`, `height`), `overlay_png_base64`, `mask_png_base64`, and `instance_count` for `YOLOv8s-seg`.

</details>

---

## 8. Web Application Features

The interface uses a clean inspection layout (light neutral surface, crimson masks for semantic models, amber boxes for `YOLOv8s-seg`, `Plus Jakarta Sans` paired with `JetBrains Mono` tabular figures). Desktop uses a sticky top bar, while mobile switches to a fixed bottom tab bar.

- **Image Lab** supports `DeepLabV3+ (RGB)`, `U-Net 4-Ch (+TDisp_G)`, and `YOLOv8s-seg (External)`. Includes drag-and-drop upload, direct mobile camera capture (`capture="environment"`), six Pothole-600 test presets, a draggable before/after split slider, overlay/mask/ground-truth views, threshold control (`0.10` to `0.90`), PNG export, and live browser-side `IoU`, `Dice`, `Precision`, and `Recall` scoring against ground truth.
- **Video Inspector** bundles three road clips (landscape and portrait) with a live playback model toggle across all three models (`DeepLabV3+`, `U-Net 4-Ch (0-TDisp)`, and `YOLOv8s-seg`) that keeps playback timestamp intact, plus an explicit zero-disparity notice when inspecting the 4-channel model on monocular footage. Includes `AI Overlay`, `Original`, and `Side-by-Side` modes, a clickable SVG damage-coverage timeline color-coded per model, clip severity breakdown bars, and an `Analyze Frame` button that runs live ONNX inference on the paused video frame using any of the three models.
- **Benchmarks** displays an interactive metric bar chart, a sortable table of all eight NB 05 entries, ONNX speedup comparisons, and academic credits.

---

## 9. Repository Layout

<details>
<summary><b>Expand full directory tree</b></summary>

<br/>

```text
roadscan-pothole600/
├── frontend/                              # Next.js 15 + Tailwind CSS v4 (Vercel Root Directory)
│   ├── public/
│   │   ├── demo/                          # 3 clips (raw, DeepLabV3+, U-Net 4-Ch, YOLOv8s-seg, JSON)
│   │   └── samples/                       # 6 Pothole-600 triplets (rgb, tdisp, label)
│   └── src/
│       ├── app/                           # layout.tsx, globals.css, page.tsx
│       ├── components/                    # RoadScanApp, ImageLab, CompareSlider, VideoInspector, BenchmarksView
│       └── lib/                           # api.ts, data.ts, metrics.ts, types.ts
├── backend/                               # FastAPI + ONNX Runtime + Gradio ZeroGPU entrypoint
│   ├── app.py                             # /health, /predict/*, pure NumPy YOLOv8 decoder
│   ├── requirements.txt                   # Lightweight CPU deps (no PyTorch or Ultralytics)
│   ├── Dockerfile                         # Optional Docker template (port 7860)
│   ├── .dockerignore
│   └── README.md                          # HF Spaces YAML metadata (sdk gradio)
├── scripts/
│   ├── export_to_onnx.py                  # Export PyTorch checkpoints to ONNX
│   ├── prepare_test_samples.py            # Curate 6 Pothole-600 presets
│   ├── process_video_demo.py              # Batch DeepLabV3+ H.264 video + JSON pipeline
│   ├── process_video_unet4ch.py           # Batch U-Net 4-Ch (0-TDisp) H.264 video + JSON pipeline
│   ├── process_video_yolov8.py            # Batch YOLOv8s-seg H.264 video + JSON pipeline
│   └── build_en_diagrams.py               # Generate English draw.io and PNG diagrams
├── notebooks/                             # 7 executed notebooks (NB 00 to NB 06)
├── results/                               # NB 05 comparison CSV and 6 PNG charts
├── docs/
│   ├── assets/roadscan_cover.jpeg         # Hero banner
│   ├── diagrams/                          # EN & ID .drawio sources + 6 rendered EN PNGs
│   ├── presentation/                      # Final slide deck (PDF and PPTX)
│   ├── references/                        # APA 7th bibliography (.txt)
│   └── report/                            # Final academic report (PDF)
├── .gitignore                             # Excludes .pth, .onnx, .pt, raw videos, node_modules
├── LICENSE                                # MIT License
└── README.md
```

</details>

---

## 10. Running Locally

Requirements are Python `3.10+`, Node.js `20+`, and `npm`.

```bash
# Terminal 1 (Backend, auto-fetches ONNX weights from Hugging Face Hub on first run)
cd backend
pip install -r requirements.txt
python app.py

# Terminal 2 (Frontend)
cd frontend
npm install
cp .env.local.example .env.local
npm run dev
```

Open `http://localhost:3000` on your computer. When `NEXT_PUBLIC_API_URL` is left unset, [`frontend/src/lib/api.ts`](frontend/src/lib/api.ts) automatically points requests to `http://<current-hostname>:7860`, so phones on the same Wi-Fi network can test against your laptop immediately.

---

## 11. Notebooks, Report, and Slides

| Artifact | File | Notes |
| --- | --- | --- |
| NB 00 (EDA) | [`00_EDA_Pothole600_Comprehensive.ipynb`](notebooks/00_EDA_Pothole600_Comprehensive.ipynb) | MD5/dHash audit, pixel balance, `TDisp_G` stats |
| NB 01 (Baselines) | [`01-baseline-cnn-scratch.ipynb`](notebooks/01-baseline-cnn-scratch.ipynb) | `SimpleCNN_Scratch` and `UNet_Scratch` |
| NB 02 (U-Net RGB) | [`02-unet-resnet34-rgb.ipynb`](notebooks/02-unet-resnet34-rgb.ipynb) | ResNet-34 frozen vs. fine-tuning |
| NB 03 (DeepLabV3+) | [`03-deeplabv3p-effnetb2.ipynb`](notebooks/03-deeplabv3p-effnetb2.ipynb) | EfficientNet-B2 (`8.64M` params) |
| NB 04 (Multimodal) | [`04-multimodal-rgb-tdisp.ipynb`](notebooks/04-multimodal-rgb-tdisp.ipynb) | 4-channel `RGB + TDisp_G` fusion |
| NB 05 (Evaluation) | [`05-test-comparison-erroranalysis.ipynb`](notebooks/05-test-comparison-erroranalysis.ipynb) | 180-image test comparison, ensembles, error plots |
| NB 06 (Repro) | [`06-colab-reproducibility-master.ipynb`](notebooks/06-colab-reproducibility-master.ipynb) | Full rerun verification (`SEED = 42`) |
| Final Report (PDF) | [`Laporan_Kelompok_6_Tugas_CPMK_3.pdf`](docs/report/Laporan_Kelompok_6_Tugas_CPMK_3.pdf) | Complete academic report (`0.90 MB`, Indonesian) |
| Slides (PDF) | [`PPT_Kelompok_6_Tugas_CPMK_3.pdf`](docs/presentation/PPT_Kelompok_6_Tugas_CPMK_3.pdf) | Final deck (`3.31 MB`) |
| Slides (PPTX) | [`PPT_Kelompok_6_Tugas_CPMK_3.pptx`](docs/presentation/PPT_Kelompok_6_Tugas_CPMK_3.pptx) | Editable PowerPoint (`9.11 MB`) |
| Diagrams (EN) | [`Architecture_Methodology_Pothole600_EN.drawio`](docs/diagrams/Architecture_Methodology_Pothole600_EN.drawio) | 6-sheet editable monochrome source |
| Results CSV | [`nb05_all_models_comparison.csv`](results/nb05_all_models_comparison.csv) | Exact NB 05 test metrics |
| References (TXT) | [`Rekomendasi_Jurnal_APA_Pothole600.txt`](docs/references/Rekomendasi_Jurnal_APA_Pothole600.txt) | Verified APA 7th citations and DOIs |

---

## 12. References

<details>
<summary><b>Expand APA 7th edition reference list (8 entries)</b></summary>

<br/>

1. Fan, R., Wang, H., Bocus, M. J., & Liu, M. (2020). We learn better road pothole detection: From attention aggregation to adversarial domain adaptation. In A. Bartoli & A. Fusiello (Eds.), *Computer Vision – ECCV 2020 Workshops* (pp. 285–300). Springer. https://doi.org/10.1007/978-3-030-66823-5_17
2. Fan, R., Ozgunalp, U., Hosking, B., Liu, M., & Pitas, I. (2020). Pothole detection based on disparity transformation and road surface modeling. *IEEE Transactions on Image Processing*, 29, 897–908. https://doi.org/10.1109/TIP.2019.2933750
3. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. In N. Navab, J. Hornegger, W. M. Wells, & A. F. Frangi (Eds.), *Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015* (pp. 234–241). Springer. https://doi.org/10.1007/978-3-319-24574-4_28
4. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). IEEE. https://doi.org/10.1109/CVPR.2016.90
5. Chen, L.-C., Zhu, Y., Papandreou, G., Schroff, F., & Adam, H. (2018). Encoder-decoder with atrous separable convolution for semantic image segmentation. In *Proceedings of the European Conference on Computer Vision (ECCV)* (pp. 801–818). Springer. https://doi.org/10.48550/arXiv.1802.02611
6. Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *Proceedings of the 36th International Conference on Machine Learning (ICML)*, PMLR 97 (pp. 6105–6114). https://proceedings.mlr.press/v97/tan19a.html
7. Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. In *Proceedings of the IEEE International Conference on Computer Vision (ICCV)* (pp. 2980–2988). IEEE. https://doi.org/10.1109/ICCV.2017.324
8. Keremberke. (2023). *YOLOv8s Pothole Segmentation* [Pretrained model weights]. Hugging Face Hub. https://huggingface.co/keremberke/yolov8s-pothole-segmentation

</details>

---

## 13. Team and Course Info

**Data Science Study Program, Faculty of Science and Technology**  
**Universitas Teknologi Yogyakarta (2026)**, *Convolutional Neural Network (Group 6)*

| Name | Student ID (NPM) |
| --- | :---: |
| Kesya Anantha Rammang | `5231811016` |
| Maulan Ahmad Muhaimin | `5231811017` |
| Lathif Ramadhan | `5231811022` |
| Rahma Fieka Januarni | `52318110023` |

---

## 14. License

Released under the [MIT License](LICENSE). Third-party datasets (`Pothole-600`) and external pretrained weights (`keremberke/yolov8s-pothole-segmentation`) remain under their original licenses.
