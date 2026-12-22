import json
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "backend" / "models" / "yolov8s_pothole_segmentation.onnx"
DEMO_DIR = BASE_DIR / "frontend" / "public" / "demo"
MANIFEST_PATH = DEMO_DIR / "manifest.json"

YOLO_SIZE = 640
CONF_THRESH = 0.25
NMS_IOU_THRESH = 0.45
INFER_STRIDE = 3  # ~8-10 Hz inference across video, smooth hold on intermediate frames


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute numerically stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def classify_severity(coverage_pct: float) -> str:
    """Map pothole area coverage percentage to severity level."""
    if coverage_pct <= 0.0:
        return "Clear"
    if coverage_pct < 2.0:
        return "Minor"
    if coverage_pct < 8.0:
        return "Moderate"
    return "Severe"


def letterbox_bgr(frame_bgr: np.ndarray) -> tuple[np.ndarray, int, int, int, int]:
    """Letterbox BGR frame to 640x640 RGB NCHW float32 tensor."""
    h, w = frame_bgr.shape[:2]
    scale = min(YOLO_SIZE / float(w), YOLO_SIZE / float(h))
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    pad_x = (YOLO_SIZE - new_w) // 2
    pad_y = (YOLO_SIZE - new_h) // 2

    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((YOLO_SIZE, YOLO_SIZE, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float32)
    return tensor, pad_x, pad_y, new_w, new_h


def infer_frame(
    session: ort.InferenceSession, input_name: str, frame_bgr: np.ndarray
) -> tuple[np.ndarray, list[tuple[int, int, int, int, float]]]:
    """Run YOLOv8s-seg ONNX inference and return union binary mask + boxes."""
    orig_h, orig_w = frame_bgr.shape[:2]
    tensor, pad_x, pad_y, new_w, new_h = letterbox_bgr(frame_bgr)
    outputs = session.run(None, {input_name: tensor})

    preds = outputs[0][0].T  # (8400, 37)
    protos = outputs[1][0]   # (32, 160, 160)
    proto_c, mh, mw = protos.shape
    num_classes = preds.shape[1] - 4 - proto_c

    scores = preds[:, 4 : 4 + num_classes].max(axis=1)
    keep_mask = scores >= CONF_THRESH
    if not np.any(keep_mask):
        return np.zeros((orig_h, orig_w), dtype=np.uint8), []

    boxes_cxcywh = preds[keep_mask, :4]
    scores = scores[keep_mask]
    mask_coeffs = preds[keep_mask, 4 + num_classes :]

    cx, cy, bw, bh = (
        boxes_cxcywh[:, 0],
        boxes_cxcywh[:, 1],
        boxes_cxcywh[:, 2],
        boxes_cxcywh[:, 3],
    )
    x1 = np.clip(cx - bw / 2.0, 0.0, float(YOLO_SIZE))
    y1 = np.clip(cy - bh / 2.0, 0.0, float(YOLO_SIZE))
    x2 = np.clip(cx + bw / 2.0, 0.0, float(YOLO_SIZE))
    y2 = np.clip(cy + bh / 2.0, 0.0, float(YOLO_SIZE))
    bboxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()

    indices = cv2.dnn.NMSBoxes(bboxes_xywh, scores.tolist(), CONF_THRESH, NMS_IOU_THRESH)
    if len(indices) == 0:
        return np.zeros((orig_h, orig_w), dtype=np.uint8), []
    keep_idx = np.array(indices).reshape(-1)[:30]

    union_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    orig_boxes: list[tuple[int, int, int, int, float]] = []

    raw_masks = sigmoid(mask_coeffs[keep_idx] @ protos.reshape(proto_c, -1)).reshape(-1, mh, mw)
    for m_arr, idx in zip(raw_masks, keep_idx):
        m_640 = cv2.resize(m_arr.astype(np.float32), (YOLO_SIZE, YOLO_SIZE), interpolation=cv2.INTER_LINEAR)
        bx1, by1, bx2, by2 = int(round(x1[idx])), int(round(y1[idx])), int(round(x2[idx])), int(round(y2[idx]))
        cropped = np.zeros((YOLO_SIZE, YOLO_SIZE), dtype=np.float32)
        cropped[by1:by2, bx1:bx2] = m_640[by1:by2, bx1:bx2]

        unpad = cropped[pad_y : pad_y + new_h, pad_x : pad_x + new_w]
        inst = cv2.resize(unpad, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        union_mask = np.maximum(union_mask, (inst >= 0.5).astype(np.uint8))

        ox1 = int(np.clip((x1[idx] - pad_x) / max(new_w, 1) * orig_w, 0, orig_w - 1))
        oy1 = int(np.clip((y1[idx] - pad_y) / max(new_h, 1) * orig_h, 0, orig_h - 1))
        ox2 = int(np.clip((x2[idx] - pad_x) / max(new_w, 1) * orig_w, 0, orig_w - 1))
        oy2 = int(np.clip((y2[idx] - pad_y) / max(new_h, 1) * orig_h, 0, orig_h - 1))
        orig_boxes.append((ox1, oy1, ox2, oy2, float(scores[idx])))

    return union_mask, orig_boxes


def render_overlay(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    boxes: list[tuple[int, int, int, int, float]],
) -> tuple[np.ndarray, dict]:
    """Draw amber YOLOv8s-seg instance mask, bounding boxes, and confidence tags."""
    out = frame_bgr.copy()
    pothole_pixels = int(mask.sum())
    total_pixels = int(mask.size)
    coverage_pct = round((pothole_pixels / max(total_pixels, 1)) * 100.0, 2)
    max_conf = round(max((b[4] for b in boxes), default=0.0), 4)
    mean_conf = round(float(np.mean([b[4] for b in boxes])), 4) if boxes else 0.0
    severity = classify_severity(coverage_pct)

    if pothole_pixels > 0:
        amber_layer = np.zeros_like(out)
        amber_layer[:, :] = (11, 158, 245)  # BGR for #F59E0B
        mask_bool = mask == 1
        out[mask_bool] = cv2.addWeighted(out, 0.54, amber_layer, 0.46, 0)[mask_bool]

    for ox1, oy1, ox2, oy2, sc in boxes:
        cv2.rectangle(out, (ox1, oy1), (ox2, oy2), (11, 158, 245), 2)
        label = f"pothole {sc:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, oy1)
        cv2.rectangle(out, (ox1, ty - th - 4), (ox1 + tw + 6, ty), (11, 158, 245), -1)
        cv2.putText(out, label, (ox1 + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (24, 24, 27), 1, cv2.LINE_AA)

    return out, {
        "coverage_pct": coverage_pct,
        "pothole_pixels": pothole_pixels,
        "max_conf": max_conf,
        "mean_conf": mean_conf,
        "severity": severity,
        "instance_count": len(boxes),
    }


def transcode_h264(input_path: Path, output_path: Path) -> None:
    """Transcode video to browser-compatible H.264 MP4 with faststart."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    """Generate YOLOv8s-seg overlays and telemetry for all clips in manifest.json."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    for clip in manifest:
        clip_id = clip["id"]
        raw_path = DEMO_DIR / Path(clip["raw_url"]).name
        out_seg_name = f"{clip_id}_yolov8_segmented.mp4"
        out_tel_name = f"{clip_id}_yolov8_telemetry.json"
        out_seg_path = DEMO_DIR / out_seg_name
        out_tel_path = DEMO_DIR / out_tel_name

        if out_seg_path.exists() and out_tel_path.exists():
            telemetry = json.loads(out_tel_path.read_text(encoding="utf-8"))
            print(f"[SKIP] {clip_id} yolov8 already exists")
        else:
            cap = cv2.VideoCapture(str(raw_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or clip["fps"]
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frames = []
            while True:
                ret, frm = cap.read()
                if not ret:
                    break
                frames.append(frm)
            cap.release()

            n_frames = len(frames)
            print(f"[RUN]  {clip_id} yolov8 ({w}x{h} @ {fps:.2f} FPS, {n_frames} frames, stride={INFER_STRIDE})")
            t_start = time.perf_counter()

            tmp_mp4 = DEMO_DIR / f"_tmp_{clip_id}_yolo.mp4"
            writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

            telemetry_step = max(1, int(round(fps * 0.2)))
            telemetry_frames: list[dict] = []
            all_coverages: list[float] = []
            severity_counts = {"Clear": 0, "Minor": 0, "Moderate": 0, "Severe": 0}
            infer_times_ms: list[float] = []

            last_mask = np.zeros((h, w), dtype=np.uint8)
            last_boxes: list[tuple[int, int, int, int, float]] = []

            for i, frm in enumerate(frames):
                if i % INFER_STRIDE == 0 or i == n_frames - 1:
                    t0 = time.perf_counter()
                    last_mask, last_boxes = infer_frame(session, input_name, frm)
                    infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

                overlay, metrics = render_overlay(frm, last_mask, last_boxes)
                writer.write(overlay)

                all_coverages.append(metrics["coverage_pct"])
                severity_counts[metrics["severity"]] += 1
                if i % telemetry_step == 0 or i == n_frames - 1:
                    telemetry_frames.append({"frame": i, "t": round(i / fps, 2), **metrics})

            writer.release()
            transcode_h264(tmp_mp4, out_seg_path)
            tmp_mp4.unlink(missing_ok=True)

            detected_frames = sum(1 for c in all_coverages if c > 0.0)
            telemetry = {
                "source_filename": raw_path.name,
                "model": "YOLOv8s_Seg_External",
                "threshold": CONF_THRESH,
                "fps": round(fps, 2),
                "width": w,
                "height": h,
                "total_frames": n_frames,
                "duration_sec": round(n_frames / fps, 2),
                "mean_infer_ms": round(float(np.mean(infer_times_ms)), 2),
                "summary": {
                    "max_coverage_pct": round(float(max(all_coverages)), 2),
                    "mean_coverage_pct": round(float(np.mean(all_coverages)), 2),
                    "detected_frame_ratio_pct": round((detected_frames / max(n_frames, 1)) * 100.0, 1),
                    "severity_counts": severity_counts,
                },
                "frames": telemetry_frames,
            }
            out_tel_path.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
            print(
                f"[DONE] {clip_id} yolov8 in {time.perf_counter()-t_start:.1f}s | "
                f"seg={out_seg_path.stat().st_size/(1024*1024):.2f}MB | "
                f"max_cov={telemetry['summary']['max_coverage_pct']}% | "
                f"mean_infer={telemetry['mean_infer_ms']}ms"
            )

        # Ensure manifest exposes both models cleanly while remaining backward compatible
        rgb_tel = json.loads((DEMO_DIR / Path(clip["telemetry_url"]).name).read_text(encoding="utf-8"))
        clip["models"] = {
            "rgb": {
                "label": "DeepLabV3+ (RGB)",
                "segmented_url": clip["segmented_url"],
                "telemetry_url": clip["telemetry_url"],
                "max_coverage_pct": rgb_tel["summary"]["max_coverage_pct"],
                "mean_coverage_pct": rgb_tel["summary"]["mean_coverage_pct"],
            },
            "yolov8": {
                "label": "YOLOv8s-seg (External)",
                "segmented_url": f"/demo/{out_seg_name}",
                "telemetry_url": f"/demo/{out_tel_name}",
                "max_coverage_pct": telemetry["summary"]["max_coverage_pct"],
                "mean_coverage_pct": telemetry["summary"]["mean_coverage_pct"],
            },
        }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Updated {MANIFEST_PATH} with multi-model video tracks.")


if __name__ == "__main__":
    main()
