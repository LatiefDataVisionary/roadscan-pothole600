---
title: RoadScan Pothole-600 API
emoji: 🛣️
colorFrom: red
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# RoadScan Pothole-600 Segmentation API

FastAPI + ONNX Runtime inference backend serving:
- `GET /health` — Server status and loaded models
- `POST /predict/rgb` — `DeepLabV3P_EffNetB2_RGB` (3-channel RGB semantic segmentation)
- `POST /predict/multimodal` — `UNet_ResNet34_4Ch_RGB_TDispG` (4-channel RGB + `TDisp_G`)
- `POST /predict/yolov8` — `YOLOv8s_Seg_External` (instance segmentation comparison)

ONNX weights are automatically downloaded at startup from [`latief18/pothole600-onnx-segmentation`](https://huggingface.co/latief18/pothole600-onnx-segmentation).
