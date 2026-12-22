import json
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent.parent
VIDEOS_INPUT_DIR = BASE_DIR / "videos_input"
MODEL_PATH = BASE_DIR / "backend" / "models" / "deeplab_effb2_rgb.onnx"
OUTPUT_DIR = BASE_DIR / "frontend" / "public" / "demo"

IMG_SIZE = 384
MAX_OUTPUT_SIDE = 854
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
THRESHOLD = 0.50
INFER_STRIDE = 2

# Stable metadata mapping for known clips; unknown future clips auto-generate slugs
CLIP_SPECS = [
    {
        "match": "Rangoon",
        "id": "rangoon_road",
        "title": "Rangoon Road",
        "subtitle": "Urban Dashcam · 360p Landscape",
        "prefix": "demo",  # Reuse already-processed demo_raw/segmented/telemetry
    },
    {
        "match": "1080P",
        "id": "pothole_hd",
        "title": "Severe Pothole Road",
        "subtitle": "HD Road Footage · Scaled 480p",
        "prefix": "pothole_hd",
    },
    {
        "match": "Mumbai",
        "id": "mumbai_highway",
        "title": "Mumbai–Ahmedabad Hwy",
        "subtitle": "Highway Clip · Portrait",
        "prefix": "mumbai_highway",
    },
]


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute numerically stable sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def preprocess_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR OpenCV frame to normalized NCHW float32 tensor."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    norm = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)


def classify_severity(coverage_pct: float) -> str:
    """Map pothole area coverage percentage to severity level."""
    if coverage_pct <= 0.0:
        return "Clear"
    if coverage_pct < 2.0:
        return "Minor"
    if coverage_pct < 8.0:
        return "Moderate"
    return "Severe"


def compute_target_size(width: int, height: int) -> tuple[int, int]:
    """Scale dimensions so longest side <= MAX_OUTPUT_SIDE and both are even."""
    scale = min(1.0, MAX_OUTPUT_SIDE / float(max(width, height)))
    tw = max(2, int(round(width * scale / 2.0)) * 2)
    th = max(2, int(round(height * scale / 2.0)) * 2)
    return tw, th


def render_overlay(frame_bgr: np.ndarray, prob_map: np.ndarray) -> tuple[np.ndarray, dict]:
    """Blend segmentation mask and contours onto the frame and compute metrics."""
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
        crimson_layer = np.zeros_like(out)
        crimson_layer[:, :] = (68, 68, 239)
        mask_bool = mask == 1
        out[mask_bool] = cv2.addWeighted(out, 0.52, crimson_layer, 0.48, 0)[mask_bool]
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (165, 165, 252), 2)

    return out, {
        "coverage_pct": coverage_pct,
        "pothole_pixels": pothole_pixels,
        "max_conf": max_conf,
        "mean_conf": mean_conf,
        "severity": severity,
    }


def transcode_h264(input_path: Path, output_path: Path, target_w: int, target_h: int) -> None:
    """Transcode video to browser-friendly H.264 MP4 with faststart and scaling."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_path),
        "-vf",
        f"scale={target_w}:{target_h}",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def resolve_spec(filename: str) -> dict:
    """Match a video filename to its clip specification or build a default."""
    for spec in CLIP_SPECS:
        if spec["match"].lower() in filename.lower():
            return spec
    stem = "".join(c if c.isalnum() else "_" for c in Path(filename).stem).strip("_").lower()
    slug = stem[:24] or "clip"
    return {
        "match": filename,
        "id": slug,
        "title": Path(filename).stem[:28],
        "subtitle": "Custom Road Clip",
        "prefix": slug,
    }


def process_single_video(video_path: Path, spec: dict, session: ort.InferenceSession) -> dict:
    """Process one video file unless outputs already exist, returning manifest entry."""
    prefix = spec["prefix"]
    raw_mp4 = OUTPUT_DIR / f"{prefix}_raw.mp4"
    seg_mp4 = OUTPUT_DIR / f"{prefix}_segmented.mp4"
    telemetry_path = OUTPUT_DIR / f"{prefix}_telemetry.json"

    if raw_mp4.exists() and seg_mp4.exists() and telemetry_path.exists():
        telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
        print(f"[SKIP] {spec['id']} already exists ({telemetry['duration_sec']}s, {telemetry['width']}x{telemetry['height']})")
    else:
        input_name = session.get_inputs()[0].name
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        target_w, target_h = compute_target_size(orig_w, orig_h)

        frames_bgr: list[np.ndarray] = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if (orig_w, orig_h) != (target_w, target_h):
                frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
            frames_bgr.append(frame)
        cap.release()

        n_frames = len(frames_bgr)
        print(f"[RUN]  {spec['id']} ({video_path.name}) -> {target_w}x{target_h} @ {fps:.2f} FPS, {n_frames} frames")
        t_start = time.perf_counter()

        key_indices = list(range(0, n_frames, INFER_STRIDE))
        if key_indices[-1] != n_frames - 1:
            key_indices.append(n_frames - 1)

        key_probs: dict[int, np.ndarray] = {}
        infer_times_ms: list[float] = []
        for k_idx in key_indices:
            tensor = preprocess_bgr(frames_bgr[k_idx])
            t0 = time.perf_counter()
            logits = session.run(None, {input_name: tensor})[0]
            infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
            key_probs[k_idx] = sigmoid(logits[0, 0]).astype(np.float32)

        temp_seg = OUTPUT_DIR / f"_tmp_{prefix}_seg.mp4"
        writer = cv2.VideoWriter(
            str(temp_seg),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (target_w, target_h),
        )

        telemetry_step = max(1, int(round(fps * 0.2)))
        telemetry_frames: list[dict] = []
        all_coverages: list[float] = []
        severity_counts = {"Clear": 0, "Minor": 0, "Moderate": 0, "Severe": 0}

        key_pos = 0
        for i, frame in enumerate(frames_bgr):
            while key_pos + 1 < len(key_indices) and key_indices[key_pos + 1] < i:
                key_pos += 1
            k0 = key_indices[key_pos]
            k1 = key_indices[min(key_pos + 1, len(key_indices) - 1)]
            if k0 == k1 or i == k0:
                prob_map = key_probs[k0]
            else:
                alpha = (i - k0) / float(k1 - k0)
                prob_map = (1.0 - alpha) * key_probs[k0] + alpha * key_probs[k1]

            overlay_frame, metrics = render_overlay(frame, prob_map)
            writer.write(overlay_frame)

            all_coverages.append(metrics["coverage_pct"])
            severity_counts[metrics["severity"]] += 1

            if i % telemetry_step == 0 or i == n_frames - 1:
                telemetry_frames.append({"frame": i, "t": round(i / fps, 2), **metrics})

        writer.release()
        transcode_h264(temp_seg, seg_mp4, target_w, target_h)
        transcode_h264(video_path, raw_mp4, target_w, target_h)
        temp_seg.unlink(missing_ok=True)

        detected_frames = sum(1 for c in all_coverages if c > 0.0)
        telemetry = {
            "source_filename": video_path.name,
            "model": "DeepLabV3P_EffNetB2_RGB",
            "threshold": THRESHOLD,
            "fps": round(fps, 2),
            "width": target_w,
            "height": target_h,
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
        telemetry_path.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")

        elapsed = round(time.perf_counter() - t_start, 2)
        print(
            f"[DONE] {spec['id']} in {elapsed}s | "
            f"raw={raw_mp4.stat().st_size/(1024*1024):.2f}MB, "
            f"seg={seg_mp4.stat().st_size/(1024*1024):.2f}MB, "
            f"max_cov={telemetry['summary']['max_coverage_pct']}%"
        )

    orientation = "portrait" if telemetry["height"] > telemetry["width"] else "landscape"
    return {
        "id": spec["id"],
        "title": spec["title"],
        "subtitle": spec["subtitle"],
        "orientation": orientation,
        "duration_sec": telemetry["duration_sec"],
        "width": telemetry["width"],
        "height": telemetry["height"],
        "fps": telemetry["fps"],
        "max_coverage_pct": telemetry["summary"]["max_coverage_pct"],
        "mean_coverage_pct": telemetry["summary"]["mean_coverage_pct"],
        "raw_url": f"/demo/{prefix}_raw.mp4",
        "segmented_url": f"/demo/{prefix}_segmented.mp4",
        "telemetry_url": f"/demo/{prefix}_telemetry.json",
    }


def main() -> None:
    """Process all MP4 clips in videos_input/ and emit demo/manifest.json."""
    mp4_files = sorted(VIDEOS_INPUT_DIR.glob("*.mp4"))
    if not mp4_files:
        raise FileNotFoundError(f"No .mp4 files found in {VIDEOS_INPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])

    manifest_items = []
    # Keep deterministic order matching CLIP_SPECS
    ordered = sorted(
        [(resolve_spec(p.name), p) for p in mp4_files],
        key=lambda item: next(
            (idx for idx, s in enumerate(CLIP_SPECS) if s["id"] == item[0]["id"]),
            len(CLIP_SPECS),
        ),
    )
    for spec, path in ordered:
        manifest_items.append(process_single_video(path, spec, session))

    manifest_path = OUTPUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_items, indent=2), encoding="utf-8")
    print(f"Updated manifest.json with {len(manifest_items)} clips.")


if __name__ == "__main__":
    main()
