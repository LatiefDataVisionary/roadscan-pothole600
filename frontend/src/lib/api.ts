import type { HealthResponse, PredictionResponse } from "./types";

const ENV_API_URL = (process.env.NEXT_PUBLIC_API_URL || "").trim().replace(/\/+$/, "");

/**
 * Resolve the backend API base URL.
 * - In production (Vercel), uses NEXT_PUBLIC_API_URL.
 * - In local/LAN testing (when unset), matches the current browser hostname on port 7860
 *   so both localhost (laptop) and 192.168.x.x (mobile on Wi-Fi) work automatically.
 */
export function getApiBaseUrl(): string {
  if (ENV_API_URL) return ENV_API_URL;
  if (typeof window !== "undefined" && window.location.hostname) {
    return `${window.location.protocol}//${window.location.hostname}:7860`;
  }
  return "http://127.0.0.1:7860";
}

export async function checkBackendHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch(`${getApiBaseUrl()}/health`, {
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

  const res = await fetch(`${getApiBaseUrl()}/predict/rgb`, {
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

  const res = await fetch(`${getApiBaseUrl()}/predict/yolov8`, {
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

  const res = await fetch(`${getApiBaseUrl()}/predict/multimodal`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(errText || `Prediction failed (${res.status})`);
  }
  return res.json();
}
