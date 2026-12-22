import os

os.environ["GRADIO_SPACES_ENABLE_HOT_RELOAD"] = "0"
os.environ.pop("GRADIO_HOT_RELOAD", None)

try:
    import spaces  # Must be imported at top level before Gradio/ML libs on ZeroGPU
except ImportError:
    spaces = None

import base64
import io
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

IMG_SIZE = 384
YOLO_IMG_SIZE = 640
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
TDISP_G_MEAN = 0.26572
TDISP_G_STD = 0.29975

HF_REPO_ID = os.getenv("HF_REPO_ID", "latief18/pothole600-onnx-segmentation")
MODELS_DIR = Path(__file__).parent / "models"
YOLO_MODEL_FILENAME = "yolov8s_pothole_segmentation.onnx"

sessions: dict[str, ort.InferenceSession] = {}
_load_lock = threading.Lock()


def _resolve_model_path(filename: str) -> str:
    """Resolve local ONNX model path or download from Hugging Face Hub."""
    local_path = MODELS_DIR / filename
    if local_path.exists():
        return str(local_path)
    target_dir = MODELS_DIR if os.access(MODELS_DIR.parent, os.W_OK) else Path("/tmp/pothole_models")
    target_dir.mkdir(parents=True, exist_ok=True)
    cached_path = target_dir / filename
    if cached_path.exists():
        return str(cached_path)
    return hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=filename,
        local_dir=str(target_dir),
    )


def _load_sessions() -> None:
    """Load all ONNX Runtime sessions into memory (thread-safe)."""
    with _load_lock:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]

        if "rgb" not in sessions:
            sessions["rgb"] = ort.InferenceSession(
                _resolve_model_path("deeplab_effb2_rgb.onnx"),
                sess_options=opts,
                providers=providers,
            )
        if "multimodal" not in sessions:
            sessions["multimodal"] = ort.InferenceSession(
                _resolve_model_path("unet_resnet34_4ch.onnx"),
                sess_options=opts,
                providers=providers,
            )
        if "yolov8" not in sessions:
            try:
                sessions["yolov8"] = ort.InferenceSession(
                    _resolve_model_path(YOLO_MODEL_FILENAME),
                    sess_options=opts,
                    providers=providers,
                )
            except Exception as exc:
                print(f"[INFO] Optional model {YOLO_MODEL_FILENAME} not loaded: {exc}")


def _ensure_session(name: str) -> ort.InferenceSession:
    """Return a loaded ONNX session, loading on demand if background init is still running."""
    if name not in sessions:
        _load_sessions()
    if name not in sessions:
        raise HTTPException(status_code=503, detail=f"Model '{name}' is not loaded yet.")
    return sessions[name]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _preprocess_rgb(image_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
    """Decode image bytes, resize to 384x384, and normalize with ImageNet stats."""
    orig = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    resized = orig.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    norm = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)
    return tensor, orig


def _preprocess_tdisp(tdisp_bytes: bytes) -> np.ndarray:
    """Decode TDisp_G disparity image, resize to 384x384, and normalize."""
    img = Image.open(io.BytesIO(tdisp_bytes)).convert("L")
    resized = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    norm = (arr - TDISP_G_MEAN) / TDISP_G_STD
    return norm[None, None, :, :].astype(np.float32)


def _encode_overlay_and_mask(
    orig_img: Image.Image,
    prob_map: np.ndarray,
    threshold: float,
) -> tuple[str, str, dict]:
    """Generate base64 PNG overlay and binary mask, plus coverage metrics."""
    orig_w, orig_h = orig_img.size
    prob_pil = Image.fromarray((prob_map * 255.0).astype(np.uint8), mode="L")
    prob_resized = np.asarray(
        prob_pil.resize((orig_w, orig_h), Image.BILINEAR), dtype=np.float32
    ) / 255.0

    binary_mask = (prob_resized >= threshold).astype(np.uint8)
    pothole_pixels = int(binary_mask.sum())
    total_pixels = int(binary_mask.size)
    coverage_pct = round((pothole_pixels / max(total_pixels, 1)) * 100.0, 2)
    max_conf = round(float(prob_resized.max()), 4)
    mean_conf = (
        round(float(prob_resized[binary_mask == 1].mean()), 4)
        if pothole_pixels > 0
        else 0.0
    )

    if coverage_pct == 0.0:
        severity = "Clear"
    elif coverage_pct < 2.0:
        severity = "Minor"
    elif coverage_pct < 8.0:
        severity = "Moderate"
    else:
        severity = "Severe"

    orig_rgba = orig_img.convert("RGBA")
    overlay_arr = np.zeros((orig_h, orig_w, 4), dtype=np.uint8)
    overlay_arr[binary_mask == 1] = [239, 68, 68, 145]
    overlay_layer = Image.fromarray(overlay_arr, mode="RGBA")
    blended = Image.alpha_composite(orig_rgba, overlay_layer).convert("RGB")

    buf_overlay = io.BytesIO()
    blended.save(buf_overlay, format="PNG")
    overlay_b64 = base64.b64encode(buf_overlay.getvalue()).decode("utf-8")

    mask_img = Image.fromarray((binary_mask * 255).astype(np.uint8), mode="L")
    buf_mask = io.BytesIO()
    mask_img.save(buf_mask, format="PNG")
    mask_b64 = base64.b64encode(buf_mask.getvalue()).decode("utf-8")

    metrics = {
        "pothole_pixels": pothole_pixels,
        "total_pixels": total_pixels,
        "coverage_pct": coverage_pct,
        "max_confidence": max_conf,
        "mean_confidence": mean_conf,
        "severity": severity,
        "width": orig_w,
        "height": orig_h,
    }
    return overlay_b64, mask_b64, metrics


def _letterbox_image(
    orig_img: Image.Image, target_size: int = YOLO_IMG_SIZE
) -> tuple[np.ndarray, float, int, int, int, int]:
    """Resize with aspect ratio preserved and gray padding (114,114,114)."""
    orig_w, orig_h = orig_img.size
    scale = min(target_size / float(orig_w), target_size / float(orig_h))
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2

    resized = orig_img.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    canvas.paste(resized, (pad_x, pad_y))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
    return tensor, scale, pad_x, pad_y, new_w, new_h


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    """Greedy Non-Maximum Suppression in pure NumPy."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        order = order[1:][iou <= iou_thresh]
    return keep


router = APIRouter()
CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "*",
}


@router.options("/health")
@router.options("/predict/rgb")
@router.options("/predict/multimodal")
@router.options("/predict/yolov8")
def preflight():
    """Handle CORS preflight requests."""
    return JSONResponse(content={"ok": True}, headers=CORS_HEADERS)


@router.get("/health")
def health():
    """Health check endpoint."""
    return JSONResponse(
        content={
            "status": "ok",
            "models_loaded": list(sessions.keys()),
            "hf_repo_id": HF_REPO_ID,
        },
        headers=CORS_HEADERS,
    )


@router.post("/predict/rgb")
async def predict_rgb(
    file: UploadFile = File(...),
    threshold: float = Form(0.5),
):
    """Run DeepLabV3+ EfficientNet-B2 (3-channel RGB) segmentation."""
    sess = _ensure_session("rgb")
    try:
        image_bytes = await file.read()
        tensor, orig_img = _preprocess_rgb(image_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    t0 = time.perf_counter()
    input_name = sess.get_inputs()[0].name
    logits = sess.run(None, {input_name: tensor})[0]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    prob_map = _sigmoid(logits[0, 0])
    overlay_b64, mask_b64, metrics = _encode_overlay_and_mask(orig_img, prob_map, threshold)

    return JSONResponse(
        content={
            "model": "DeepLabV3P_EffNetB2_RGB",
            "latency_ms": latency_ms,
            "threshold": threshold,
            "metrics": metrics,
            "overlay_png_base64": overlay_b64,
            "mask_png_base64": mask_b64,
        },
        headers=CORS_HEADERS,
    )


@router.post("/predict/multimodal")
async def predict_multimodal(
    rgb_file: UploadFile = File(...),
    tdisp_file: Optional[UploadFile] = File(None),
    threshold: float = Form(0.5),
):
    """Run U-Net ResNet-34 (4-channel RGB + TDisp_G) segmentation."""
    sess = _ensure_session("multimodal")
    try:
        rgb_bytes = await rgb_file.read()
        rgb_tensor, orig_img = _preprocess_rgb(rgb_bytes)
        if tdisp_file is not None:
            tdisp_bytes = await tdisp_file.read()
            tdisp_tensor = _preprocess_tdisp(tdisp_bytes)
        else:
            tdisp_tensor = np.zeros((1, 1, IMG_SIZE, IMG_SIZE), dtype=np.float32)
        tensor_4ch = np.concatenate([rgb_tensor, tdisp_tensor], axis=1).astype(np.float32)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid input: {exc}") from exc

    t0 = time.perf_counter()
    input_name = sess.get_inputs()[0].name
    logits = sess.run(None, {input_name: tensor_4ch})[0]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    prob_map = _sigmoid(logits[0, 0])
    overlay_b64, mask_b64, metrics = _encode_overlay_and_mask(orig_img, prob_map, threshold)

    return JSONResponse(
        content={
            "model": "UNet_ResNet34_4Ch_RGB_TDispG",
            "latency_ms": latency_ms,
            "threshold": threshold,
            "used_tdisp": tdisp_file is not None,
            "metrics": metrics,
            "overlay_png_base64": overlay_b64,
            "mask_png_base64": mask_b64,
        },
        headers=CORS_HEADERS,
    )


@router.post("/predict/yolov8")
async def predict_yolov8(
    file: UploadFile = File(...),
    threshold: float = Form(0.25),
):
    """Run external comparison model YOLOv8s-seg (pure NumPy/Pillow decode)."""
    sess = _ensure_session("yolov8")
    try:
        image_bytes = await file.read()
        orig_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        orig_w, orig_h = orig_img.size
        tensor, _scale, pad_x, pad_y, new_w, new_h = _letterbox_image(orig_img, YOLO_IMG_SIZE)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    t0 = time.perf_counter()
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: tensor})
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    preds = outputs[0][0].T
    protos = outputs[1][0]
    proto_c, mh, mw = protos.shape
    num_classes = preds.shape[1] - 4 - proto_c

    boxes_cxcywh = preds[:, :4]
    class_scores = preds[:, 4 : 4 + num_classes]
    scores = class_scores.max(axis=1)
    mask_coeffs = preds[:, 4 + num_classes :]

    keep_mask = scores >= threshold
    boxes_cxcywh = boxes_cxcywh[keep_mask]
    scores = scores[keep_mask]
    mask_coeffs = mask_coeffs[keep_mask]

    if len(scores) > 0:
        cx, cy, bw, bh = (
            boxes_cxcywh[:, 0],
            boxes_cxcywh[:, 1],
            boxes_cxcywh[:, 2],
            boxes_cxcywh[:, 3],
        )
        boxes_xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        boxes_xyxy = np.clip(boxes_xyxy, 0.0, float(YOLO_IMG_SIZE))
        keep_idx = _nms_xyxy(boxes_xyxy, scores, iou_thresh=0.45)[:50]
    else:
        boxes_xyxy = np.zeros((0, 4), dtype=np.float32)
        keep_idx = []

    union_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    orig_boxes: list[tuple[int, int, int, int, float]] = []

    if keep_idx:
        k_coeffs = mask_coeffs[keep_idx]
        k_boxes = boxes_xyxy[keep_idx]
        k_scores = scores[keep_idx]

        raw_masks = _sigmoid(k_coeffs @ protos.reshape(proto_c, -1)).reshape(-1, mh, mw)
        for m_arr, box, sc in zip(raw_masks, k_boxes, k_scores):
            m_pil = Image.fromarray((m_arr * 255.0).astype(np.uint8), mode="L").resize(
                (YOLO_IMG_SIZE, YOLO_IMG_SIZE), Image.BILINEAR
            )
            m_640 = np.asarray(m_pil, dtype=np.float32) / 255.0

            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cropped = np.zeros_like(m_640)
            cropped[max(y1, 0) : min(y2, YOLO_IMG_SIZE), max(x1, 0) : min(x2, YOLO_IMG_SIZE)] = m_640[
                max(y1, 0) : min(y2, YOLO_IMG_SIZE), max(x1, 0) : min(x2, YOLO_IMG_SIZE)
            ]

            unpad = cropped[pad_y : pad_y + new_h, pad_x : pad_x + new_w]
            unpad_pil = Image.fromarray((unpad * 255.0).astype(np.uint8), mode="L").resize(
                (orig_w, orig_h), Image.BILINEAR
            )
            inst_prob = np.asarray(unpad_pil, dtype=np.float32) / 255.0
            inst_bin = (inst_prob >= 0.5).astype(np.uint8)
            union_mask = np.maximum(union_mask, inst_bin)

            ox1 = int(np.clip((box[0] - pad_x) / max(new_w, 1) * orig_w, 0, orig_w - 1))
            oy1 = int(np.clip((box[1] - pad_y) / max(new_h, 1) * orig_h, 0, orig_h - 1))
            ox2 = int(np.clip((box[2] - pad_x) / max(new_w, 1) * orig_w, 0, orig_w - 1))
            oy2 = int(np.clip((box[3] - pad_y) / max(new_h, 1) * orig_h, 0, orig_h - 1))
            orig_boxes.append((ox1, oy1, ox2, oy2, float(sc)))

    pothole_pixels = int(union_mask.sum())
    total_pixels = int(union_mask.size)
    coverage_pct = round((pothole_pixels / max(total_pixels, 1)) * 100.0, 2)
    max_conf = round(float(max((b[4] for b in orig_boxes), default=0.0)), 4)
    mean_conf = round(float(np.mean([b[4] for b in orig_boxes])), 4) if orig_boxes else 0.0

    if coverage_pct == 0.0:
        severity = "Clear"
    elif coverage_pct < 2.0:
        severity = "Minor"
    elif coverage_pct < 8.0:
        severity = "Moderate"
    else:
        severity = "Severe"

    orig_rgba = orig_img.convert("RGBA")
    overlay_arr = np.zeros((orig_h, orig_w, 4), dtype=np.uint8)
    overlay_arr[union_mask == 1] = [245, 158, 11, 130]
    blended = Image.alpha_composite(orig_rgba, Image.fromarray(overlay_arr, mode="RGBA")).convert("RGB")
    draw = ImageDraw.Draw(blended)
    for ox1, oy1, ox2, oy2, sc in orig_boxes:
        draw.rectangle([ox1, oy1, ox2, oy2], outline=(245, 158, 11), width=2)
        tag = f"pothole {sc:.2f}"
        ty = max(0, oy1 - 14)
        draw.rectangle([ox1, ty, min(orig_w, ox1 + len(tag) * 6 + 6), ty + 14], fill=(245, 158, 11))
        draw.text((ox1 + 3, ty + 2), tag, fill=(24, 24, 27))

    buf_overlay = io.BytesIO()
    blended.save(buf_overlay, format="PNG")
    overlay_b64 = base64.b64encode(buf_overlay.getvalue()).decode("utf-8")

    buf_mask = io.BytesIO()
    Image.fromarray((union_mask * 255).astype(np.uint8), mode="L").save(buf_mask, format="PNG")
    mask_b64 = base64.b64encode(buf_mask.getvalue()).decode("utf-8")

    return JSONResponse(
        content={
            "model": "YOLOv8s_Seg_External",
            "latency_ms": latency_ms,
            "threshold": threshold,
            "instance_count": len(orig_boxes),
            "metrics": {
                "pothole_pixels": pothole_pixels,
                "total_pixels": total_pixels,
                "coverage_pct": coverage_pct,
                "max_confidence": max_conf,
                "mean_confidence": mean_conf,
                "severity": severity,
                "width": orig_w,
                "height": orig_h,
            },
            "overlay_png_base64": overlay_b64,
            "mask_png_base64": mask_b64,
        },
        headers=CORS_HEADERS,
    )


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Load ONNX Runtime sessions on local FastAPI startup."""
    _load_sessions()
    yield
    sessions.clear()


app = FastAPI(title="Pothole-600 Segmentation API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)


@app.get("/")
def root_health():
    """Root health endpoint for local runs."""
    return health()


if spaces is not None:

    @spaces.GPU
    def _zerogpu_ping(status_req: str) -> str:
        """ZeroGPU-decorated handler required by Hugging Face Spaces."""
        loaded = ", ".join(sessions.keys()) if sessions else "warming up"
        return f"OK ({status_req}) | models: {loaded}"

else:

    def _zerogpu_ping(status_req: str) -> str:
        loaded = ", ".join(sessions.keys()) if sessions else "warming up"
        return f"OK ({status_req}) | models: {loaded}"


try:
    import gradio as gr

    with gr.Blocks(title="RoadScan Pothole-600 API") as demo:
        gr.Markdown(
            "# RoadScan Pothole-600 Segmentation API\n"
            "FastAPI + ONNX Runtime endpoints active:\n"
            "- `GET /health`\n"
            "- `POST /predict/rgb`\n"
            "- `POST /predict/multimodal`\n"
            "- `POST /predict/yolov8`"
        )
        _btn = gr.Button("Check Backend Status")
        _inp = gr.Textbox(value="ping", visible=False)
        _out = gr.Textbox(label="Status")
        _btn.click(fn=_zerogpu_ping, inputs=_inp, outputs=_out)
except ImportError:
    demo = None


if __name__ == "__main__":
    if os.getenv("SPACE_ID") and demo is not None:
        demo.launch(server_name="0.0.0.0", ssr_mode=False, prevent_thread_lock=True)
        _old_len = len(demo.app.routes)
        demo.app.include_router(router)
        _new_routes = demo.app.routes[_old_len:]
        demo.app.routes[:] = _new_routes + demo.app.routes[:_old_len]
        threading.Thread(target=_load_sessions, daemon=True).start()
        while True:
            time.sleep(3600)
    else:
        import uvicorn

        uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
