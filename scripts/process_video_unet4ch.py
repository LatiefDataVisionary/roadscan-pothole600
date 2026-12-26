import json
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "backend" / "models" / "unet_resnet34_4ch.onnx"
DEMO_DIR = BASE_DIR / "frontend" / "public" / "demo"
MANIFEST_PATH = DEMO_DIR / "manifest.json"

IMG_SIZE = 384
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
THRESHOLD = 0.50
INFER_STRIDE = 2  # Infer every 2nd frame and linearly interpolate probability maps


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute numerically stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def preprocess_bgr_4ch(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR frame to 4-channel tensor (ImageNet RGB + zero-padded TDisp_G)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    norm_rgb = (arr - IMAGENET_MEAN) / IMAGENET_STD
    rgb_chw = np.transpose(norm_rgb, (2, 0, 1))[None, ...].astype(np.float32)
    zero_tdisp = np.zeros((1, 1, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    return np.concatenate([rgb_chw, zero_tdisp], axis=1).astype(np.float32)


def classify_severity(coverage_pct: float) -> str:
    """Map pothole area coverage percentage to severity level."""
    if coverage_pct <= 0.0:
        return "Clear"
    if coverage_pct < 2.0:
        return "Minor"
    if coverage_pct < 8.0:
        return "Moderate"
    return "Severe"


def render_overlay(frame_bgr: np.ndarray, prob_map: np.ndarray) -> tuple[np.ndarray, dict]:
    """Blend sky-blue segmentation mask and contours onto frame and compute metrics."""
    h, w = frame_bgr.shape[:2]
    prob_full = cv2.resize(prob_map, (w, h), interpolation=cv2.INTER_LINEAR)
    mask = (prob_full >= THRESHOLD).astype(np.uint8)

    pothole_pixels = int(mask.sum())
    total_pixels = int(mask.size)
    coverage_pct = round((pothole_pixels / max(total_pixels, 1)) * 100.0, 2)
    max_conf = round(float(prob_full.max()), 4)
    mean_conf = round(float(prob_full[mask == 1].mean()), 4) if pothole_pixels > 0 else 0.0
    severity = classify_severity(coverage_pct)

    out = frame_bgr.copy()
    if pothole_pixels > 0:
        sky_layer = np.zeros_like(out)
        sky_layer[:, :] = (199, 132, 2)  # BGR for #0284C7 (Sky Blue)
        mask_bool = mask == 1
        out[mask_bool] = cv2.addWeighted(out, 0.52, sky_layer, 0.48, 0)[mask_bool]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (252, 211, 125), 2)  # BGR for #7DD3FC

    return out, {
        "coverage_pct": coverage_pct,
        "pothole_pixels": pothole_pixels,
        "max_conf": max_conf,
        "mean_conf": mean_conf,
        "severity": severity,
    }


def transcode_h264(input_path: Path, output_path: Path) -> None:
    """Transcode video to browser-friendly H.264 MP4 with faststart."""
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
    """Generate U-Net ResNet-34 4-Ch (zero-TDisp) overlays and telemetry for all clips."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    for clip in manifest:
        clip_id = clip["id"]
        raw_path = DEMO_DIR / Path(clip["raw_url"]).name
        out_seg_name = f"{clip_id}_unet4ch_segmented.mp4"
        out_tel_name = f"{clip_id}_unet4ch_telemetry.json"
        out_seg_path = DEMO_DIR / out_seg_name
        out_tel_path = DEMO_DIR / out_tel_name

        if out_seg_path.exists() and out_tel_path.exists():
            telemetry = json.loads(out_tel_path.read_text(encoding="utf-8"))
            print(f"[SKIP] {clip_id} unet4ch already exists")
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
            print(f"[RUN]  {clip_id} unet4ch ({w}x{h} @ {fps:.2f} FPS, {n_frames} frames, stride={INFER_STRIDE})")
            t_start = time.perf_counter()

            key_indices = list(range(0, n_frames, INFER_STRIDE))
            if key_indices[-1] != n_frames - 1:
                key_indices.append(n_frames - 1)

            key_probs: dict[int, np.ndarray] = {}
            infer_times_ms: list[float] = []
            for k_idx in key_indices:
                tensor = preprocess_bgr_4ch(frames[k_idx])
                t0 = time.perf_counter()
                logits = session.run(None, {input_name: tensor})[0]
                infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
                key_probs[k_idx] = sigmoid(logits[0, 0]).astype(np.float32)

            tmp_mp4 = DEMO_DIR / f"_tmp_{clip_id}_unet4ch.mp4"
            writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

            telemetry_step = max(1, int(round(fps * 0.2)))
            telemetry_frames: list[dict] = []
            all_coverages: list[float] = []
            severity_counts = {"Clear": 0, "Minor": 0, "Moderate": 0, "Severe": 0}

            key_pos = 0
            for i, frm in enumerate(frames):
                while key_pos + 1 < len(key_indices) and key_indices[key_pos + 1] < i:
                    key_pos += 1
                k0 = key_indices[key_pos]
                k1 = key_indices[min(key_pos + 1, len(key_indices) - 1)]
                if k0 == k1 or i == k0:
                    prob_map = key_probs[k0]
                else:
                    alpha = (i - k0) / float(k1 - k0)
                    prob_map = (1.0 - alpha) * key_probs[k0] + alpha * key_probs[k1]

                overlay, metrics = render_overlay(frm, prob_map)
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
                "model": "UNet_ResNet34_4Ch_RGB_TDispG",
                "used_tdisp": False,
                "threshold": THRESHOLD,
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
                f"[DONE] {clip_id} unet4ch in {time.perf_counter()-t_start:.1f}s | "
                f"seg={out_seg_path.stat().st_size/(1024*1024):.2f}MB | "
                f"max_cov={telemetry['summary']['max_coverage_pct']}% | "
                f"mean_cov={telemetry['summary']['mean_coverage_pct']}% | "
                f"mean_infer={telemetry['mean_infer_ms']}ms"
            )

        clip.setdefault("models", {})
        clip["models"]["multimodal"] = {
            "label": "U-Net 4-Ch (0-TDisp)",
            "segmented_url": f"/demo/{out_seg_name}",
            "telemetry_url": f"/demo/{out_tel_name}",
            "max_coverage_pct": telemetry["summary"]["max_coverage_pct"],
            "mean_coverage_pct": telemetry["summary"]["mean_coverage_pct"],
        }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Updated {MANIFEST_PATH} with multimodal (U-Net 4-Ch) video tracks.")


if __name__ == "__main__":
    main()
