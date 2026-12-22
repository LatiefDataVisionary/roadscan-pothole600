import type { HealthResponse, PredictionResponse } from "./types";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:7860"
).replace(/\/+$/, "");

export async function checkBackendHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/health`, {
    method: "GET",
    cache: "no-store",
    signal,
  });
  if (!res.ok) {
    throw new Error(`Health check failed (${res.status})`);
  }
  return res.json();
}

export async function predictRgb(
  file: Blob,
  filename: string,
  threshold: number
): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("file", file, filename);
  form.append("threshold", String(threshold));

  const res = await fetch(`${API_BASE_URL}/predict/rgb`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(errText || `Prediction failed (${res.status})`);
  }
  return res.json();
}

export async function predictYolov8(
  file: Blob,
  filename: string,
  threshold: number
): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("file", file, filename);
  form.append("threshold", String(threshold));

  const res = await fetch(`${API_BASE_URL}/predict/yolov8`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(errText || `Prediction failed (${res.status})`);
  }
  return res.json();
}

export async function predictMultimodal(
  rgbFile: Blob,
  rgbFilename: string,
  tdispFile: Blob | null,
  tdispFilename: string | null,
  threshold: number
): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("rgb_file", rgbFile, rgbFilename);
  if (tdispFile) {
    form.append("tdisp_file", tdispFile, tdispFilename || "tdisp.png");
  }
  form.append("threshold", String(threshold));

  const res = await fetch(`${API_BASE_URL}/predict/multimodal`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(errText || `Prediction failed (${res.status})`);
  }
  return res.json();
}
