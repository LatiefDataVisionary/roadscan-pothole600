import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_TESTING_DIR = Path(
    r"D:\Kuliah\Sains Data Sem 7\Convolutional Neural Network\Tugas\Tugas Kelompok\codingan\data\testing"
)
SAMPLES_OUT_DIR = BASE_DIR / "frontend" / "public" / "samples"


def main() -> None:
    """Select diverse Pothole-600 test triplets and bundle them for the web demo."""
    rgb_dir = DATA_TESTING_DIR / "rgb"
    tdisp_dir = DATA_TESTING_DIR / "tdisp"
    label_dir = DATA_TESTING_DIR / "label"

    stats = []
    for p in sorted(rgb_dir.glob("*.png")):
        lbl = np.asarray(Image.open(label_dir / p.name).convert("L"))
        fg_pct = float((lbl > 127).mean() * 100.0)
        stats.append((p.name, fg_pct))

    # Pick 6 samples spanning small, medium, and large potholes
    stats_sorted = sorted([s for s in stats if s[1] > 0.2], key=lambda x: x[1])
    n = len(stats_sorted)
    chosen_indices = [
        int(n * 0.08),
        int(n * 0.25),
        int(n * 0.45),
        int(n * 0.65),
        int(n * 0.85),
        int(n * 0.96),
    ]
    labels_desc = [
        "Tiny Crack / Small Pothole",
        "Minor Edge Defect",
        "Moderate Single Pothole",
        "Multi-Region Surface Wear",
        "Large Deep Pothole",
        "Severe Broad Damage",
    ]

    for sub in ("rgb", "tdisp", "label"):
        (SAMPLES_OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    manifest = []
    for idx, desc in zip(chosen_indices, labels_desc):
        name, fg_pct = stats_sorted[idx]
        for sub in ("rgb", "tdisp", "label"):
            shutil.copy2(DATA_TESTING_DIR / sub / name, SAMPLES_OUT_DIR / sub / name)
        manifest.append(
            {
                "id": name.replace(".png", ""),
                "filename": name,
                "title": desc,
                "gt_coverage_pct": round(fg_pct, 2),
                "rgb_url": f"/samples/rgb/{name}",
                "tdisp_url": f"/samples/tdisp/{name}",
                "label_url": f"/samples/label/{name}",
            }
        )

    (SAMPLES_OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(manifest)} sample triplets in {SAMPLES_OUT_DIR}:")
    for item in manifest:
        print(f"  {item['filename']} -> {item['title']} (GT={item['gt_coverage_pct']}%)")


if __name__ == "__main__":
    main()
