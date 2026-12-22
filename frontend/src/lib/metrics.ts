import type { GroundTruthScores, SeverityLevel } from "./types";

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = (e) => reject(e);
    img.src = src;
  });
}

/**
 * Compute pixel-level IoU, Dice, Precision, and Recall in-browser
 * between a predicted binary mask PNG and an official Pothole-600 GT label.
 */
export async function computeMaskScores(
  predMaskDataUrl: string,
  gtLabelUrl: string
): Promise<GroundTruthScores> {
  const [predImg, gtImg] = await Promise.all([
    loadImage(predMaskDataUrl),
    loadImage(gtLabelUrl),
  ]);

  const w = gtImg.naturalWidth || 400;
  const h = gtImg.naturalHeight || 400;

  const predCanvas = document.createElement("canvas");
  predCanvas.width = w;
  predCanvas.height = h;
  const predCtx = predCanvas.getContext("2d");

  const gtCanvas = document.createElement("canvas");
  gtCanvas.width = w;
  gtCanvas.height = h;
  const gtCtx = gtCanvas.getContext("2d");

  if (!predCtx || !gtCtx) {
    return { iou: 0, dice: 0, precision: 0, recall: 0 };
  }

  predCtx.drawImage(predImg, 0, 0, w, h);
  gtCtx.drawImage(gtImg, 0, 0, w, h);

  const pData = predCtx.getImageData(0, 0, w, h).data;
  const gData = gtCtx.getImageData(0, 0, w, h).data;

  let tp = 0;
  let fp = 0;
  let fn = 0;

  for (let i = 0; i < pData.length; i += 4) {
    const p = pData[i] >= 128;
    const g = gData[i] >= 128;
    if (p && g) tp++;
    else if (p && !g) fp++;
    else if (!p && g) fn++;
  }

  const iou = tp + fp + fn > 0 ? tp / (tp + fp + fn) : 1;
  const dice = 2 * tp + fp + fn > 0 ? (2 * tp) / (2 * tp + fp + fn) : 1;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;

  return {
    iou: Number(iou.toFixed(4)),
    dice: Number(dice.toFixed(4)),
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
  };
}

export function severityStyle(severity: SeverityLevel): {
  bg: string;
  text: string;
  dot: string;
  border: string;
} {
  switch (severity) {
    case "Clear":
      return {
        bg: "bg-emerald-50",
        text: "text-emerald-800",
        dot: "bg-emerald-600",
        border: "border-emerald-200",
      };
    case "Minor":
      return {
        bg: "bg-amber-50",
        text: "text-amber-800",
        dot: "bg-amber-500",
        border: "border-amber-200",
      };
    case "Moderate":
      return {
        bg: "bg-orange-50",
        text: "text-orange-800",
        dot: "bg-orange-500",
        border: "border-orange-200",
      };
    case "Severe":
      return {
        bg: "bg-red-50",
        text: "text-red-800",
        dot: "bg-red-600",
        border: "border-red-200",
      };
  }
}
