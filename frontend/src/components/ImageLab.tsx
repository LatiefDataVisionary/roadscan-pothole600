"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Camera,
  CheckCircle2,
  Download,
  ImagePlus,
  Layers,
  Loader2,
  Play,
  SlidersHorizontal,
  Upload,
} from "lucide-react";
import { predictMultimodal, predictRgb, predictYolov8 } from "@/lib/api";
import { computeMaskScores, severityStyle } from "@/lib/metrics";
import type {
  GroundTruthScores,
  ModelMode,
  PredictionResponse,
  SampleItem,
} from "@/lib/types";
import { CompareSlider } from "./CompareSlider";

type ViewMode = "compare" | "overlay" | "mask" | "original" | "gt";

interface ImageLabProps {
  apiOnline: boolean | null;
  onRetryHealth: () => void;
}

export function ImageLab({ apiOnline, onRetryHealth }: ImageLabProps) {
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [selectedSample, setSelectedSample] = useState<SampleItem | null>(null);

  const [modelMode, setModelMode] = useState<ModelMode>("rgb");
  const [threshold, setThreshold] = useState(0.5);
  const [viewMode, setViewMode] = useState<ViewMode>("compare");

  const [rgbBlob, setRgbBlob] = useState<Blob | null>(null);
  const [rgbName, setRgbName] = useState<string>("");
  const [rgbPreviewUrl, setRgbPreviewUrl] = useState<string | null>(null);

  const [tdispBlob, setTdispBlob] = useState<Blob | null>(null);
  const [tdispName, setTdispName] = useState<string>("");
  const [tdispPreviewUrl, setTdispPreviewUrl] = useState<string | null>(null);

  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [gtScores, setGtScores] = useState<GroundTruthScores | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);
  const tdispInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    fetch("/samples/manifest.json")
      .then((r) => r.json())
      .then((data: SampleItem[]) => {
        setSamples(data);
        if (data.length >= 3) {
          // Default to a representative moderate/large sample (0095.png or 0139.png)
          handleSelectSample(data[4] ?? data[2], true);
        }
      })
      .catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSelectSample = useCallback(
    async (sample: SampleItem, skipAutoRun = false) => {
      setSelectedSample(sample);
      setError(null);
      setResult(null);
      setGtScores(null);

      try {
        const [rgbRes, tdispRes] = await Promise.all([
          fetch(sample.rgb_url),
          fetch(sample.tdisp_url),
        ]);
        const [rBlob, tBlob] = await Promise.all([
          rgbRes.blob(),
          tdispRes.blob(),
        ]);

        setRgbBlob(rBlob);
        setRgbName(sample.filename);
        setRgbPreviewUrl(sample.rgb_url);

        setTdispBlob(tBlob);
        setTdispName(sample.filename);
        setTdispPreviewUrl(sample.tdisp_url);

        if (!skipAutoRun && apiOnline !== false) {
          runInferenceWith(rBlob, sample.filename, tBlob, sample.filename, modelMode, threshold, sample);
        }
      } catch {
        setError("Failed to load preset sample image.");
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [modelMode, threshold, apiOnline]
  );

  const handleUploadRgb = (file: File) => {
    if (!file.type.startsWith("image/")) {
      setError("Please select a valid image file (PNG, JPG, WebP).");
      return;
    }
    const url = URL.createObjectURL(file);
    setSelectedSample(null);
    setRgbBlob(file);
    setRgbName(file.name);
    setRgbPreviewUrl(url);
    setResult(null);
    setGtScores(null);
    setError(null);
    if (viewMode === "gt") setViewMode("compare");
  };

  const handleUploadTdisp = (file: File) => {
    if (!file.type.startsWith("image/")) {
      setError("Please select a valid disparity image file.");
      return;
    }
    const url = URL.createObjectURL(file);
    setTdispBlob(file);
    setTdispName(file.name);
    setTdispPreviewUrl(url);
    setError(null);
  };

  const runInferenceWith = async (
    targetRgb: Blob,
    targetRgbName: string,
    targetTdisp: Blob | null,
    targetTdispName: string | null,
    mode: ModelMode,
    thr: number,
    sampleCtx: SampleItem | null
  ) => {
    setLoading(true);
    setError(null);
    try {
      const resp =
        mode === "rgb"
          ? await predictRgb(targetRgb, targetRgbName, thr)
          : mode === "yolov8"
          ? await predictYolov8(targetRgb, targetRgbName, thr)
          : await predictMultimodal(targetRgb, targetRgbName, targetTdisp, targetTdispName, thr);
      setResult(resp);

      if (sampleCtx) {
        const maskUrl = `data:image/png;base64,${resp.mask_png_base64}`;
        const scores = await computeMaskScores(maskUrl, sampleCtx.label_url);
        setGtScores(scores);
      } else {
        setGtScores(null);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Inference request failed.";
      setError(
        msg.includes("Failed to fetch")
          ? "Cannot reach the FastAPI ONNX backend. Make sure it is running or configured via NEXT_PUBLIC_API_URL."
          : msg
      );
      onRetryHealth();
    } finally {
      setLoading(false);
    }
  };

  const handleRun = () => {
    if (!rgbBlob) {
      setError("Upload a road image or pick a Pothole-600 preset first.");
      return;
    }
    runInferenceWith(
      rgbBlob,
      rgbName || "image.png",
      tdispBlob,
      tdispName || null,
      modelMode,
      threshold,
      selectedSample
    );
  };

  const handleDownloadOverlay = () => {
    if (!result) return;
    const link = document.createElement("a");
    link.href = `data:image/png;base64,${result.overlay_png_base64}`;
    link.download = `roadscan_${modelMode}_${rgbName || "output"}.png`;
    link.click();
  };

  const overlayUrl = result ? `data:image/png;base64,${result.overlay_png_base64}` : null;
  const maskUrl = result ? `data:image/png;base64,${result.mask_png_base64}` : null;
  const sevStyle = result ? severityStyle(result.metrics.severity) : null;

  return (
    <div className="space-y-6">
      {/* Page Title Bar */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-zinc-900 sm:text-2xl">
            Image Segmentation Lab
          </h1>
          <p className="text-sm text-zinc-500">
            Run pixel-level pothole detection using ONNX Runtime CPU models (384×384 inference).
          </p>
        </div>
        {result && (
          <button
            type="button"
            onClick={handleDownloadOverlay}
            className="inline-flex items-center justify-center gap-1.5 self-start rounded-md border border-zinc-200 bg-white px-3 py-1.5 text-xs font-medium text-zinc-700 transition hover:bg-zinc-50 sm:self-auto"
          >
            <Download className="h-3.5 w-3.5" />
            Export Overlay PNG
          </button>
        )}
      </div>

      {/* Main Split Grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Controls Column */}
        <div className="space-y-4 lg:col-span-4">
          {/* Model Selector Card */}
          <div className="rounded-xl border border-zinc-200 bg-white p-4">
            <div className="mb-2.5 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-zinc-500">
                Architecture
              </span>
              <Layers className="h-3.5 w-3.5 text-zinc-400" />
            </div>
            <div className="grid grid-cols-3 gap-1 rounded-lg bg-zinc-100 p-1">
              <button
                type="button"
                onClick={() => {
                  setModelMode("rgb");
                  setResult(null);
                  setGtScores(null);
                }}
                className={`rounded-md px-2 py-2 text-left transition ${
                  modelMode === "rgb"
                    ? "bg-white text-zinc-900 shadow-sm"
                    : "text-zinc-600 hover:text-zinc-900"
                }`}
              >
                <div className="text-[11px] font-semibold">DeepLabV3+</div>
                <div className="mt-0.5 font-mono text-[9px] text-zinc-500">
                  RGB · 3-Ch
                </div>
              </button>
              <button
                type="button"
                onClick={() => {
                  setModelMode("multimodal");
                  setResult(null);
                  setGtScores(null);
                }}
                className={`rounded-md px-2 py-2 text-left transition ${
                  modelMode === "multimodal"
                    ? "bg-white text-zinc-900 shadow-sm"
                    : "text-zinc-600 hover:text-zinc-900"
                }`}
              >
                <div className="text-[11px] font-semibold">U-Net 4-Ch</div>
                <div className="mt-0.5 font-mono text-[9px] text-zinc-500">
                  +TDisp_G
                </div>
              </button>
              <button
                type="button"
                onClick={() => {
                  setModelMode("yolov8");
                  setThreshold((t) => (t === 0.5 ? 0.25 : t));
                  setResult(null);
                  setGtScores(null);
                }}
                className={`rounded-md px-2 py-2 text-left transition ${
                  modelMode === "yolov8"
                    ? "bg-white text-zinc-900 shadow-sm"
                    : "text-zinc-600 hover:text-zinc-900"
                }`}
              >
                <div className="text-[11px] font-semibold">YOLOv8s-seg</div>
                <div className="mt-0.5 font-mono text-[9px] text-amber-700">
                  External
                </div>
              </button>
            </div>
            <p className="mt-2.5 text-xs leading-relaxed text-zinc-500">
              {modelMode === "rgb" ? (
                "Semantic segmentation optimized for standard road photos & phone cameras (31.08 MB ONNX, Test IoU 0.7289)."
              ) : modelMode === "multimodal" ? (
                "Top single Pothole-600 model combining RGB + stereo TDisp_G depth cues (93.23 MB ONNX, Test IoU 0.7953)."
              ) : (
                <>
                  External comparison model (
                  <a
                    href="https://huggingface.co/keremberke/yolov8s-pothole-segmentation"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="underline decoration-zinc-300 underline-offset-2 hover:text-zinc-900"
                  >
                    keremberke/yolov8s-pothole-segmentation
                  </a>
                  , instance masks + boxes, amber overlay). Default conf 0.25.
                </>
              )}
            </p>
          </div>

          {/* Upload & Input Card */}
          <div className="rounded-xl border border-zinc-200 bg-white p-4 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-zinc-500">
                Input Frame
              </span>
              <span className="font-mono text-[11px] text-zinc-400 truncate max-w-[160px]">
                {rgbName || "No file"}
              </span>
            </div>

            {/* Drop zone */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragActive(false);
                const f = e.dataTransfer.files?.[0];
                if (f) handleUploadRgb(f);
              }}
              onClick={() => fileInputRef.current?.click()}
              className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-4 py-5 text-center transition ${
                dragActive
                  ? "border-red-500 bg-red-50/60"
                  : "border-zinc-300 bg-zinc-50/70 hover:border-zinc-400 hover:bg-zinc-50"
              }`}
            >
              <ImagePlus className="h-5 w-5 text-zinc-500" />
              <p className="mt-1.5 text-xs font-medium text-zinc-700">
                Drop road image or click to browse
              </p>
              <p className="mt-0.5 text-[11px] text-zinc-400">PNG, JPG, WebP</p>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleUploadRgb(f);
                  e.target.value = "";
                }}
              />
            </div>

            {/* Action buttons: Camera (mobile-friendly) + Browse */}
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-3 py-2 text-xs font-medium text-zinc-700 transition hover:bg-zinc-50"
              >
                <Upload className="h-3.5 w-3.5" />
                Upload RGB
              </button>
              <button
                type="button"
                onClick={() => cameraInputRef.current?.click()}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-3 py-2 text-xs font-medium text-zinc-700 transition hover:bg-zinc-50"
              >
                <Camera className="h-3.5 w-3.5" />
                Camera
              </button>
              <input
                ref={cameraInputRef}
                type="file"
                accept="image/*"
                capture="environment"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleUploadRgb(f);
                  e.target.value = "";
                }}
              />
            </div>

            {/* Optional TDisp_G channel upload in 4-Ch mode */}
            {modelMode === "multimodal" && (
              <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <div className="text-xs font-medium text-zinc-800">
                      TDisp_G Disparity Map
                    </div>
                    <div className="truncate font-mono text-[10px] text-zinc-500">
                      {tdispBlob
                        ? `${tdispName} (attached)`
                        : "Optional — zero-padded if omitted"}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => tdispInputRef.current?.click()}
                    className="shrink-0 rounded-md border border-zinc-200 bg-white px-2.5 py-1 text-[11px] font-medium text-zinc-700 hover:bg-zinc-100"
                  >
                    {tdispBlob ? "Replace" : "Attach"}
                  </button>
                  <input
                    ref={tdispInputRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleUploadTdisp(f);
                      e.target.value = "";
                    }}
                  />
                </div>
                {tdispPreviewUrl && (
                  <div className="mt-2 flex items-center gap-2">
                    <img
                      src={tdispPreviewUrl}
                      alt="TDisp_G preview"
                      className="h-10 w-10 rounded border border-zinc-200 object-cover"
                    />
                    <span className="text-[11px] text-zinc-500">
                      4th input channel ready for stereo-assisted segmentation.
                    </span>
                  </div>
                )}
              </div>
            )}

            {/* Threshold slider */}
            <div className="pt-1">
              <div className="mb-1.5 flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-xs font-medium text-zinc-700">
                  <SlidersHorizontal className="h-3.5 w-3.5 text-zinc-400" />
                  Probability Threshold
                </span>
                <span className="font-mono text-xs font-semibold tabular-nums text-zinc-900">
                  {threshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(parseFloat(e.target.value))}
                className="telemetry-slider w-full"
              />
              <div className="mt-1 flex justify-between font-mono text-[10px] text-zinc-400">
                <span>0.10 (High Recall)</span>
                <span>0.50</span>
                <span>0.90 (Strict)</span>
              </div>
            </div>

            {/* Run CTA */}
            <button
              type="button"
              onClick={handleRun}
              disabled={loading || !rgbBlob}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-zinc-900 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Running ONNX Inference...
                </>
              ) : (
                <>
                  <Play className="h-4 w-4 fill-current" />
                  Run Segmentation
                </>
              )}
            </button>

            {error && (
              <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{error}</span>
              </div>
            )}
          </div>

          {/* Preset Pothole-600 Samples */}
          <div className="rounded-xl border border-zinc-200 bg-white p-4">
            <div className="mb-2.5 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-zinc-500">
                Pothole-600 Test Presets
              </span>
              <span className="font-mono text-[10px] text-zinc-400">
                RGB + TDisp + GT
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2">
              {samples.map((s) => {
                const active = selectedSample?.id === s.id;
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => handleSelectSample(s, false)}
                    className={`group overflow-hidden rounded-lg border text-left transition ${
                      active
                        ? "border-zinc-900 ring-1 ring-zinc-900"
                        : "border-zinc-200 hover:border-zinc-400"
                    }`}
                  >
                    <div className="relative aspect-square overflow-hidden bg-zinc-100">
                      <img
                        src={s.rgb_url}
                        alt={s.title}
                        className="h-full w-full object-cover transition duration-200 group-hover:scale-105"
                      />
                      <span className="absolute bottom-1 right-1 rounded bg-zinc-950/75 px-1 py-0.5 font-mono text-[9px] text-white">
                        {s.gt_coverage_pct}%
                      </span>
                    </div>
                    <div className="px-1.5 py-1">
                      <div className="truncate font-mono text-[10px] font-medium text-zinc-700">
                        {s.filename}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Viewer & Telemetry Column */}
        <div className="space-y-4 lg:col-span-8">
          <div className="rounded-xl border border-zinc-200 bg-white p-4">
            {/* Viewer Header */}
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-1 rounded-lg bg-zinc-100 p-1">
                {(
                  [
                    { id: "compare", label: "Compare" },
                    { id: "overlay", label: "Overlay" },
                    { id: "mask", label: "Mask" },
                    { id: "original", label: "Original" },
                    ...(selectedSample ? [{ id: "gt", label: "Ground Truth" }] : []),
                  ] as { id: ViewMode; label: string }[]
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setViewMode(tab.id)}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                      viewMode === tab.id
                        ? "bg-white text-zinc-900 shadow-sm"
                        : "text-zinc-600 hover:text-zinc-900"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
              {selectedSample && (
                <span className="text-xs text-zinc-500">
                  Preset: <span className="font-medium text-zinc-800">{selectedSample.title}</span>
                </span>
              )}
            </div>

            {/* Canvas Display */}
            <div className="relative overflow-hidden rounded-lg bg-zinc-950">
              {!rgbPreviewUrl ? (
                <div className="flex aspect-square max-h-[540px] w-full flex-col items-center justify-center text-zinc-400">
                  <ImagePlus className="h-8 w-8 opacity-40" />
                  <p className="mt-2 text-xs">Select a preset or upload a road photo</p>
                </div>
              ) : viewMode === "compare" && overlayUrl ? (
                <CompareSlider
                  beforeSrc={rgbPreviewUrl}
                  afterSrc={overlayUrl}
                  beforeLabel="Original"
                  afterLabel={
                    modelMode === "rgb"
                      ? "DeepLabV3+"
                      : modelMode === "yolov8"
                      ? `YOLOv8s-seg (${result?.instance_count ?? 0})`
                      : "U-Net 4-Ch"
                  }
                />
              ) : (
                <div className="relative flex aspect-square max-h-[540px] w-full items-center justify-center bg-zinc-950">
                  <img
                    src={
                      viewMode === "overlay" && overlayUrl
                        ? overlayUrl
                        : viewMode === "mask" && maskUrl
                        ? maskUrl
                        : viewMode === "gt" && selectedSample
                        ? selectedSample.label_url
                        : rgbPreviewUrl
                    }
                    alt="Inspection preview"
                    className="max-h-[540px] w-full object-contain"
                  />
                  {viewMode === "compare" && !overlayUrl && (
                    <span className="absolute bottom-3 left-1/2 -translate-x-1/2 rounded-full bg-zinc-900/85 px-3 py-1 text-xs font-medium text-zinc-100 backdrop-blur-sm">
                      Click “Run Segmentation” to inspect overlay
                    </span>
                  )}
                </div>
              )}

              {loading && (
                <div className="absolute inset-0 flex items-center justify-center bg-zinc-950/55 backdrop-blur-[2px]">
                  <div className="inline-flex items-center gap-2 rounded-lg bg-white px-4 py-2 text-xs font-medium text-zinc-900 shadow-lg">
                    <Loader2 className="h-4 w-4 animate-spin text-red-600" />
                    Segmenting frame via ONNX Runtime...
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Metrics Strip */}
          {result ? (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
              <div className="rounded-xl border border-zinc-200 bg-white p-3.5">
                <div className="text-[11px] font-medium text-zinc-500">Severity</div>
                <div className="mt-1.5">
                  <span
                    className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${sevStyle?.bg} ${sevStyle?.text} ${sevStyle?.border}`}
                  >
                    <span className={`h-1.5 w-1.5 rounded-full ${sevStyle?.dot}`} />
                    {result.metrics.severity}
                  </span>
                </div>
              </div>

              <div className="rounded-xl border border-zinc-200 bg-white p-3.5">
                <div className="text-[11px] font-medium text-zinc-500">Area Coverage</div>
                <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-zinc-900">
                  {result.metrics.coverage_pct.toFixed(2)}%
                </div>
              </div>

              <div className="rounded-xl border border-zinc-200 bg-white p-3.5">
                <div className="text-[11px] font-medium text-zinc-500">
                  {result.instance_count !== undefined ? "Instances" : "Pothole Pixels"}
                </div>
                <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-zinc-900">
                  {result.instance_count !== undefined
                    ? `${result.instance_count} box${result.instance_count === 1 ? "" : "es"}`
                    : result.metrics.pothole_pixels.toLocaleString("en-US")}
                </div>
              </div>

              <div className="rounded-xl border border-zinc-200 bg-white p-3.5">
                <div className="text-[11px] font-medium text-zinc-500">Max / Mean Conf</div>
                <div className="mt-1 font-mono text-base font-semibold tabular-nums text-zinc-900">
                  {(result.metrics.max_confidence * 100).toFixed(1)}%{" "}
                  <span className="text-xs font-normal text-zinc-400">
                    / {(result.metrics.mean_confidence * 100).toFixed(1)}%
                  </span>
                </div>
              </div>

              <div className="col-span-2 rounded-xl border border-zinc-200 bg-white p-3.5 sm:col-span-1">
                <div className="text-[11px] font-medium text-zinc-500">ONNX Latency</div>
                <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-zinc-900">
                  {result.latency_ms.toFixed(1)}
                  <span className="ml-1 text-xs font-normal text-zinc-500">ms</span>
                </div>
              </div>
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-zinc-200 bg-white/70 px-4 py-3 text-xs text-zinc-500">
              Telemetry readout (severity, coverage area, confidence, and inference latency) appears here after running segmentation.
            </div>
          )}

          {/* Ground Truth Live Verification Card (Presets only) */}
          {gtScores && selectedSample && (
            <div className="rounded-xl border border-zinc-200 bg-white p-4">
              <div className="mb-3 flex items-center justify-between">
                <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-zinc-800">
                  <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  Live Verification vs. Ground Truth ({selectedSample.filename})
                </div>
                <span className="font-mono text-[10px] text-zinc-400">
                  Computed in-browser
                </span>
              </div>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                {[
                  { label: "Sample IoU", val: gtScores.iou },
                  { label: "Dice (F1)", val: gtScores.dice },
                  { label: "Precision", val: gtScores.precision },
                  { label: "Recall", val: gtScores.recall },
                ].map((m) => (
                  <div
                    key={m.label}
                    className="rounded-lg bg-zinc-50 px-3 py-2 border border-zinc-100"
                  >
                    <div className="text-[11px] text-zinc-500">{m.label}</div>
                    <div className="mt-0.5 font-mono text-base font-semibold tabular-nums text-zinc-900">
                      {(m.val * 100).toFixed(2)}%
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
