"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Camera,
  Film,
  Layers,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
} from "lucide-react";
import { predictMultimodal, predictRgb, predictYolov8 } from "@/lib/api";
import { severityStyle } from "@/lib/metrics";
import type {
  ModelMode,
  PredictionResponse,
  TelemetryFrame,
  VideoDemoItem,
  VideoTelemetry,
} from "@/lib/types";

type VideoMode = "overlay" | "raw" | "split";
type PreRenderedModel = "rgb" | "multimodal" | "yolov8";

interface VideoInspectorProps {
  onRetryHealth: () => void;
}

function formatTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  const d = Math.floor((sec % 1) * 10);
  return `${m}:${String(s).padStart(2, "0")}.${d}`;
}

export function VideoInspector({ onRetryHealth }: VideoInspectorProps) {
  const [clips, setClips] = useState<VideoDemoItem[]>([]);
  const [selectedClip, setSelectedClip] = useState<VideoDemoItem | null>(null);
  const [videoModel, setVideoModel] = useState<PreRenderedModel>("rgb");
  const [liveModel, setLiveModel] = useState<ModelMode>("rgb");
  const [telemetry, setTelemetry] = useState<VideoTelemetry | null>(null);

  const [mode, setMode] = useState<VideoMode>("overlay");
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [threshold, setThreshold] = useState(0.5);

  const [liveResult, setLiveResult] = useState<PredictionResponse | null>(null);
  const [liveFrameTime, setLiveFrameTime] = useState<number | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);

  const segVideoRef = useRef<HTMLVideoElement>(null);
  const rawVideoRef = useRef<HTMLVideoElement>(null);
  const chartRef = useRef<SVGSVGElement>(null);

  const activeTrack = useMemo(() => {
    if (!selectedClip) return null;
    if (videoModel === "multimodal" && selectedClip.models?.multimodal) {
      return selectedClip.models.multimodal;
    }
    if (videoModel === "yolov8" && selectedClip.models?.yolov8) {
      return selectedClip.models.yolov8;
    }
    if (selectedClip.models?.rgb) return selectedClip.models.rgb;
    return {
      label: "DeepLabV3+ (RGB)",
      segmented_url: selectedClip.segmented_url,
      telemetry_url: selectedClip.telemetry_url,
      max_coverage_pct: selectedClip.max_coverage_pct,
      mean_coverage_pct: selectedClip.mean_coverage_pct,
    };
  }, [selectedClip, videoModel]);

  useEffect(() => {
    fetch("/demo/manifest.json")
      .then((r) => r.json())
      .then((data: VideoDemoItem[]) => {
        setClips(data);
        if (data.length > 0) setSelectedClip(data[0]);
      })
      .catch(() => {});
  }, []);

  // Reset playback & telemetry when switching clip
  useEffect(() => {
    if (!selectedClip) return;
    setIsPlaying(false);
    setCurrentTime(0);
    setLiveResult(null);
    setLiveFrameTime(null);
    setAnalyzeError(null);
    if (segVideoRef.current) {
      segVideoRef.current.pause();
      segVideoRef.current.currentTime = 0;
    }
    if (rawVideoRef.current) {
      rawVideoRef.current.pause();
      rawVideoRef.current.currentTime = 0;
    }
  }, [selectedClip]);

  // Load telemetry whenever clip or pre-rendered model track changes
  useEffect(() => {
    if (!activeTrack) return;
    fetch(activeTrack.telemetry_url)
      .then((r) => r.json())
      .then((data: VideoTelemetry) => setTelemetry(data))
      .catch(() => {});
  }, [activeTrack]);

  const handleVideoModelSwitch = (nextModel: PreRenderedModel) => {
    if (nextModel === videoModel) return;
    const activeTime =
      mode === "raw"
        ? rawVideoRef.current?.currentTime ?? currentTime
        : segVideoRef.current?.currentTime ?? currentTime;
    const wasPlaying = isPlaying;

    setVideoModel(nextModel);
    setLiveModel(nextModel);
    setThreshold(nextModel === "yolov8" ? 0.25 : 0.5);

    // Preserve timestamp & playback state after <video key={...}> remounts
    setTimeout(() => {
      const seg = segVideoRef.current;
      const raw = rawVideoRef.current;
      if (seg) {
        const restore = () => {
          seg.currentTime = activeTime;
          if (raw) raw.currentTime = activeTime;
          if (wasPlaying && mode !== "raw") {
            seg.play().catch(() => {});
          }
          seg.removeEventListener("loadedmetadata", restore);
        };
        if (seg.readyState >= 1) restore();
        else seg.addEventListener("loadedmetadata", restore);
      }
    }, 30);
  };

  const syncSeek = (targetTime: number) => {
    setCurrentTime(targetTime);
    if (segVideoRef.current) segVideoRef.current.currentTime = targetTime;
    if (rawVideoRef.current) rawVideoRef.current.currentTime = targetTime;
  };

  const handleTogglePlay = async () => {
    const seg = segVideoRef.current;
    const raw = rawVideoRef.current;
    if (isPlaying) {
      seg?.pause();
      raw?.pause();
      setIsPlaying(false);
      return;
    }

    try {
      if (mode === "split") {
        if (seg && raw) raw.currentTime = seg.currentTime;
        await Promise.allSettled([seg?.play(), raw?.play()]);
      } else if (mode === "overlay") {
        await seg?.play();
      } else {
        await raw?.play();
      }
      setIsPlaying(true);
    } catch {
      setIsPlaying(false);
    }
  };

  const handleModeSwitch = (nextMode: VideoMode) => {
    const activeTime =
      mode === "raw"
        ? rawVideoRef.current?.currentTime ?? currentTime
        : segVideoRef.current?.currentTime ?? currentTime;
    const wasPlaying = isPlaying;

    setMode(nextMode);
    requestAnimationFrame(() => {
      if (segVideoRef.current) segVideoRef.current.currentTime = activeTime;
      if (rawVideoRef.current) rawVideoRef.current.currentTime = activeTime;
      if (wasPlaying) {
        if (nextMode === "split") {
          segVideoRef.current?.play().catch(() => {});
          rawVideoRef.current?.play().catch(() => {});
        } else if (nextMode === "overlay") {
          segVideoRef.current?.play().catch(() => {});
          rawVideoRef.current?.pause();
        } else {
          rawVideoRef.current?.play().catch(() => {});
          segVideoRef.current?.pause();
        }
      }
    });
  };

  const handleTimeUpdate = (source: "seg" | "raw") => {
    const activeEl = source === "seg" ? segVideoRef.current : rawVideoRef.current;
    if (!activeEl) return;
    if ((mode === "overlay" || mode === "split") && source === "raw") return;
    if (mode === "raw" && source === "seg") return;

    setCurrentTime(activeEl.currentTime);
    if (mode === "split" && rawVideoRef.current && segVideoRef.current) {
      if (Math.abs(rawVideoRef.current.currentTime - segVideoRef.current.currentTime) > 0.15) {
        rawVideoRef.current.currentTime = segVideoRef.current.currentTime;
      }
    }
  };

  const activeFrame: TelemetryFrame | null = useMemo(() => {
    if (!telemetry || telemetry.frames.length === 0) return null;
    let closest = telemetry.frames[0];
    let minDiff = Math.abs(closest.t - currentTime);
    for (let i = 1; i < telemetry.frames.length; i++) {
      const f = telemetry.frames[i];
      const diff = Math.abs(f.t - currentTime);
      if (diff < minDiff) {
        minDiff = diff;
        closest = f;
      }
    }
    return closest;
  }, [telemetry, currentTime]);

  const handleChartSeek = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!telemetry || !chartRef.current) return;
    const rect = chartRef.current.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
    syncSeek(ratio * telemetry.duration_sec);
  };

  const handleAnalyzeCurrentFrame = async () => {
    const raw = rawVideoRef.current;
    if (!raw || !selectedClip) return;

    setAnalyzing(true);
    setAnalyzeError(null);

    try {
      if (Math.abs(raw.currentTime - currentTime) > 0.08) {
        raw.currentTime = currentTime;
        await new Promise<void>((resolve) => {
          const onSeeked = () => {
            raw.removeEventListener("seeked", onSeeked);
            resolve();
          };
          raw.addEventListener("seeked", onSeeked);
        });
      }

      const canvas = document.createElement("canvas");
      canvas.width = raw.videoWidth || selectedClip.width;
      canvas.height = raw.videoHeight || selectedClip.height;
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("Unable to initialize frame capture canvas.");
      ctx.drawImage(raw, 0, 0, canvas.width, canvas.height);

      const blob = await new Promise<Blob>((resolve, reject) => {
        canvas.toBlob(
          (b) => (b ? resolve(b) : reject(new Error("Frame encoding failed."))),
          "image/png"
        );
      });

      const fname = `${selectedClip.id}_${currentTime.toFixed(1)}s.png`;
      const resp =
        liveModel === "rgb"
          ? await predictRgb(blob, fname, threshold)
          : liveModel === "yolov8"
          ? await predictYolov8(blob, fname, threshold)
          : await predictMultimodal(blob, fname, null, null, threshold);
      setLiveResult(resp);
      setLiveFrameTime(currentTime);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Live frame analysis failed.";
      setAnalyzeError(
        msg.includes("Failed to fetch")
          ? "Cannot reach the FastAPI ONNX backend. Verify it is running via NEXT_PUBLIC_API_URL."
          : msg
      );
      onRetryHealth();
    } finally {
      setAnalyzing(false);
    }
  };

  const chartPath = useMemo(() => {
    if (!telemetry || telemetry.frames.length < 2) return { line: "", area: "", maxY: 20 };
    const w = 1000;
    const h = 160;
    const maxY = Math.max(20, Math.ceil(telemetry.summary.max_coverage_pct * 1.15));
    const pts = telemetry.frames.map((f) => {
      const x = (f.t / Math.max(telemetry.duration_sec, 0.1)) * w;
      const y = h - (f.coverage_pct / maxY) * (h - 14) - 6;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const line = `M ${pts.join(" L ")}`;
    const area = `${line} L ${w},${h} L 0,${h} Z`;
    return { line, area, maxY };
  }, [telemetry]);

  const playheadPct = telemetry
    ? Math.max(0, Math.min(100, (currentTime / Math.max(telemetry.duration_sec, 0.1)) * 100))
    : 0;

  const activeSev = activeFrame ? severityStyle(activeFrame.severity) : null;
  const totalSeverityFrames = telemetry
    ? Object.values(telemetry.summary.severity_counts).reduce((a, b) => a + b, 0)
    : 1;
  const isPortrait = selectedClip?.orientation === "portrait";
  const isYolo = videoModel === "yolov8";
  const isMultimodal = videoModel === "multimodal";
  const activeModelName = isYolo
    ? "YOLOv8s-seg"
    : isMultimodal
    ? "U-Net 4-Ch (0-TDisp)"
    : "DeepLabV3+";
  const accentStroke = isYolo ? "#d97706" : isMultimodal ? "#0284c7" : "#dc2626";
  const hasMultimodalTrack = Boolean(selectedClip?.models?.multimodal);
  const hasYoloTrack = Boolean(selectedClip?.models?.yolov8);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-zinc-900 sm:text-2xl">
            Road Video Inspector
          </h1>
          <p className="text-sm text-zinc-500">
            {selectedClip
              ? `${selectedClip.title} (${selectedClip.duration_sec.toFixed(1)}s, ${selectedClip.fps} FPS) · compare DeepLabV3+, U-Net 4-Ch, and YOLOv8s-seg.`
              : "Pre-bundled road clips with synced segmentation telemetry."}
          </p>
        </div>

        {/* Display mode toggle */}
        <div className="flex items-center gap-1 self-start rounded-lg bg-zinc-100 p-1 sm:self-auto">
          {(
            [
              { id: "overlay", label: "AI Overlay" },
              { id: "raw", label: "Original" },
              { id: "split", label: "Side-by-Side" },
            ] as { id: VideoMode; label: string }[]
          ).map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => handleModeSwitch(m.id)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
                mode === m.id
                  ? "bg-white text-zinc-900 shadow-sm"
                  : "text-zinc-600 hover:text-zinc-900"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
      </div>

      {/* Multi-Clip Selector */}
      {clips.length > 0 && (
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
          {clips.map((clip) => {
            const active = selectedClip?.id === clip.id;
            const clipPeak =
              videoModel === "multimodal" && clip.models?.multimodal
                ? clip.models.multimodal.max_coverage_pct
                : videoModel === "yolov8" && clip.models?.yolov8
                ? clip.models.yolov8.max_coverage_pct
                : clip.max_coverage_pct;
            return (
              <button
                key={clip.id}
                type="button"
                onClick={() => setSelectedClip(clip)}
                className={`flex items-start justify-between gap-2 rounded-xl border p-3.5 text-left transition ${
                  active
                    ? "border-zinc-900 bg-white ring-1 ring-zinc-900"
                    : "border-zinc-200 bg-white hover:border-zinc-400"
                }`}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <Film
                      className={`h-3.5 w-3.5 shrink-0 ${
                        active
                          ? isYolo
                            ? "text-amber-600"
                            : isMultimodal
                            ? "text-sky-600"
                            : "text-red-600"
                          : "text-zinc-400"
                      }`}
                    />
                    <span className="truncate text-xs font-semibold text-zinc-900">
                      {clip.title}
                    </span>
                  </div>
                  <p className="mt-0.5 truncate text-[11px] text-zinc-500">
                    {clip.subtitle}
                  </p>
                </div>
                <div className="shrink-0 text-right font-mono text-[10px] tabular-nums">
                  <div className="font-semibold text-zinc-800">
                    {clip.duration_sec.toFixed(1)}s
                  </div>
                  <div
                    className={
                      isYolo
                        ? "text-amber-700"
                        : isMultimodal
                        ? "text-sky-700"
                        : "text-red-700"
                    }
                  >
                    peak {clipPeak.toFixed(1)}%
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      )}

      {/* Pre-rendered Video Model Switcher Bar */}
      <div className="rounded-xl border border-zinc-200 bg-white p-3 space-y-2.5">
        <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-2 text-xs font-semibold text-zinc-700">
            <Layers className="h-3.5 w-3.5 text-zinc-400" />
            Video Playback Model
          </div>
          <div className="grid grid-cols-1 gap-1 rounded-lg bg-zinc-100 p-1 sm:grid-cols-3 sm:w-auto">
            <button
              type="button"
              onClick={() => handleVideoModelSwitch("rgb")}
              className={`inline-flex items-center justify-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                videoModel === "rgb"
                  ? "bg-white text-zinc-900 shadow-sm"
                  : "text-zinc-600 hover:text-zinc-900"
              }`}
            >
              <span className="h-2 w-2 rounded-full bg-red-600" />
              DeepLabV3+ (RGB)
            </button>
            <button
              type="button"
              onClick={() => handleVideoModelSwitch("multimodal")}
              disabled={!hasMultimodalTrack}
              className={`inline-flex items-center justify-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition disabled:opacity-40 ${
                videoModel === "multimodal"
                  ? "bg-white text-zinc-900 shadow-sm"
                  : "text-zinc-600 hover:text-zinc-900"
              }`}
            >
              <span className="h-2 w-2 rounded-full bg-sky-600" />
              U-Net 4-Ch (0-TDisp)
            </button>
            <button
              type="button"
              onClick={() => handleVideoModelSwitch("yolov8")}
              disabled={!hasYoloTrack}
              className={`inline-flex items-center justify-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition disabled:opacity-40 ${
                videoModel === "yolov8"
                  ? "bg-white text-zinc-900 shadow-sm"
                  : "text-zinc-600 hover:text-zinc-900"
              }`}
            >
              <span className="h-2 w-2 rounded-full bg-amber-500" />
              YOLOv8s-seg (External)
            </button>
          </div>
        </div>
        {isMultimodal && (
          <p className="rounded-lg border border-sky-200 bg-sky-50 px-3 py-1.5 text-[11px] text-sky-900">
            Zero-padded <span className="font-mono font-semibold">TDisp_G</span> channel. These YouTube clips are monocular RGB videos without stereo depth maps, so channel 4 is filled with zeros for real-world ablation comparison.
          </p>
        )}
      </div>

      {/* Video Player Card */}
      <div className="rounded-xl border border-zinc-200 bg-white p-4 space-y-4">
        <div
          className={`grid gap-3 ${
            mode === "split" ? "grid-cols-1 md:grid-cols-2" : "grid-cols-1"
          }`}
        >
          {/* Segmented Video */}
          <div
            className={`relative overflow-hidden rounded-lg bg-zinc-950 flex items-center justify-center ${
              mode === "raw" ? "hidden" : "flex"
            }`}
          >
            <video
              key={activeTrack?.segmented_url}
              ref={segVideoRef}
              src={activeTrack?.segmented_url}
              playsInline
              muted
              preload="auto"
              onTimeUpdate={() => handleTimeUpdate("seg")}
              onEnded={() => setIsPlaying(false)}
              className={
                isPortrait
                  ? "w-full max-h-[500px] object-contain bg-zinc-950"
                  : "w-full aspect-video object-contain bg-zinc-950"
              }
            />
            <span
              className={`pointer-events-none absolute top-3 left-3 rounded px-2 py-0.5 text-[11px] font-medium backdrop-blur-sm ${
                isYolo
                  ? "bg-amber-500/90 text-zinc-950"
                  : isMultimodal
                  ? "bg-sky-600/90 text-white"
                  : "bg-red-600/85 text-white"
              }`}
            >
              {isYolo
                ? "YOLOv8s-seg Overlay"
                : isMultimodal
                ? "U-Net 4-Ch Overlay (0-TDisp)"
                : "DeepLabV3+ Overlay"}
            </span>
            {activeFrame && (
              <span className="pointer-events-none absolute top-3 right-3 rounded bg-zinc-950/75 px-2 py-0.5 font-mono text-[11px] tabular-nums text-zinc-100 backdrop-blur-sm">
                {activeFrame.coverage_pct.toFixed(2)}% dmg
                {isYolo && activeFrame.instance_count !== undefined
                  ? ` · ${activeFrame.instance_count} box`
                  : ""}
              </span>
            )}
          </div>

          {/* Raw Video (always mounted for live frame canvas capture) */}
          <div
            className={`relative overflow-hidden rounded-lg bg-zinc-950 flex items-center justify-center ${
              mode === "overlay" ? "hidden" : "flex"
            }`}
          >
            <video
              key={selectedClip?.raw_url}
              ref={rawVideoRef}
              src={selectedClip?.raw_url}
              playsInline
              muted
              crossOrigin="anonymous"
              preload="auto"
              onTimeUpdate={() => handleTimeUpdate("raw")}
              onEnded={() => setIsPlaying(false)}
              className={
                isPortrait
                  ? "w-full max-h-[500px] object-contain bg-zinc-950"
                  : "w-full aspect-video object-contain bg-zinc-950"
              }
            />
            <span className="pointer-events-none absolute top-3 left-3 rounded bg-zinc-950/75 px-2 py-0.5 text-[11px] font-medium text-zinc-100 backdrop-blur-sm">
              Original Footage
            </span>
          </div>
        </div>

        {/* Transport & Live Analyze Bar */}
        <div className="flex flex-col gap-3 border-t border-zinc-100 pt-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleTogglePlay}
              disabled={!selectedClip}
              className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-zinc-900 px-3.5 text-xs font-medium text-white transition hover:bg-zinc-800 disabled:opacity-50"
            >
              {isPlaying ? (
                <>
                  <Pause className="h-3.5 w-3.5 fill-current" />
                  Pause
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5 fill-current" />
                  Play
                </>
              )}
            </button>
            <button
              type="button"
              onClick={() => {
                segVideoRef.current?.pause();
                rawVideoRef.current?.pause();
                setIsPlaying(false);
                syncSeek(0);
              }}
              aria-label="Restart video"
              className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-zinc-200 text-zinc-600 transition hover:bg-zinc-50 hover:text-zinc-900"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
            <span className="ml-1 font-mono text-xs tabular-nums text-zinc-600">
              {formatTime(currentTime)}
              <span className="text-zinc-400">
                {" "}
                / {formatTime(telemetry?.duration_sec ?? selectedClip?.duration_sec ?? 0)}
              </span>
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {/* Live frame inference model picker (supports all 3 models!) */}
            <select
              value={liveModel}
              onChange={(e) => {
                const next = e.target.value as ModelMode;
                setLiveModel(next);
                setThreshold(next === "yolov8" ? 0.25 : 0.5);
              }}
              aria-label="Select model for live frame analysis"
              className="h-9 rounded-lg border border-zinc-200 bg-white px-2.5 text-xs font-medium text-zinc-800 outline-none focus:border-zinc-400"
            >
              <option value="rgb">Frame Model: DeepLabV3+</option>
              <option value="yolov8">Frame Model: YOLOv8s-seg</option>
              <option value="multimodal">Frame Model: U-Net 4-Ch (0-TDisp)</option>
            </select>

            <div className="flex items-center gap-1.5">
              <SlidersHorizontal className="h-3.5 w-3.5 text-zinc-400" />
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(parseFloat(e.target.value))}
                className="telemetry-slider w-16"
              />
              <span className="w-8 font-mono text-xs font-medium tabular-nums text-zinc-800">
                {threshold.toFixed(2)}
              </span>
            </div>

            <button
              type="button"
              onClick={handleAnalyzeCurrentFrame}
              disabled={analyzing || !selectedClip}
              className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-zinc-900 bg-white px-3 text-xs font-medium text-zinc-900 transition hover:bg-zinc-900 hover:text-white disabled:opacity-50"
            >
              {analyzing ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Running...
                </>
              ) : (
                <>
                  <Camera className="h-3.5 w-3.5" />
                  Analyze Frame
                </>
              )}
            </button>
          </div>
        </div>

        {/* Interactive Coverage Timeline Sparkline */}
        {telemetry && (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px] text-zinc-500">
              <span>
                {activeModelName} damage timeline (click anywhere to seek)
              </span>
              <span className="font-mono text-[10px] text-zinc-400">
                Dashed: Severe threshold (8%)
              </span>
            </div>
            <div className="relative overflow-hidden rounded-lg border border-zinc-200 bg-zinc-50">
              <svg
                ref={chartRef}
                viewBox="0 0 1000 160"
                preserveAspectRatio="none"
                onClick={handleChartSeek}
                className="block h-28 w-full cursor-pointer"
              >
                <defs>
                  <linearGradient id="covGradVideo" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor={accentStroke} stopOpacity="0.28" />
                    <stop offset="100%" stopColor={accentStroke} stopOpacity="0.02" />
                  </linearGradient>
                </defs>

                <line
                  x1="0"
                  x2="1000"
                  y1={160 - (8 / chartPath.maxY) * 146 - 6}
                  y2={160 - (8 / chartPath.maxY) * 146 - 6}
                  stroke={accentStroke}
                  strokeOpacity="0.35"
                  strokeDasharray="6 6"
                  strokeWidth="1.5"
                />
                <line
                  x1="0"
                  x2="1000"
                  y1={160 - (2 / chartPath.maxY) * 146 - 6}
                  y2={160 - (2 / chartPath.maxY) * 146 - 6}
                  stroke="#a1a1aa"
                  strokeOpacity="0.4"
                  strokeDasharray="4 4"
                  strokeWidth="1"
                />

                <path d={chartPath.area} fill="url(#covGradVideo)" />
                <path
                  d={chartPath.line}
                  fill="none"
                  stroke={accentStroke}
                  strokeWidth="2.2"
                  vectorEffect="non-scaling-stroke"
                />
              </svg>

              <div
                className="pointer-events-none absolute inset-y-0 w-[1.5px] bg-zinc-900"
                style={{ left: `${playheadPct}%` }}
              >
                <div className="h-2.5 w-2.5 -translate-x-1/2 rounded-full bg-zinc-900" />
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Live Synced Telemetry Readouts */}
      {activeFrame && (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="rounded-xl border border-zinc-200 bg-white p-3.5">
            <div className="text-[11px] font-medium text-zinc-500">Frame Severity</div>
            <div className="mt-1.5">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${activeSev?.bg} ${activeSev?.text} ${activeSev?.border}`}
              >
                <span className={`h-1.5 w-1.5 rounded-full ${activeSev?.dot}`} />
                {activeFrame.severity}
              </span>
            </div>
          </div>

          <div className="rounded-xl border border-zinc-200 bg-white p-3.5">
            <div className="text-[11px] font-medium text-zinc-500">Current Coverage</div>
            <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-zinc-900">
              {activeFrame.coverage_pct.toFixed(2)}%
            </div>
          </div>

          <div className="rounded-xl border border-zinc-200 bg-white p-3.5">
            <div className="text-[11px] font-medium text-zinc-500">
              {isYolo && activeFrame.instance_count !== undefined
                ? "Detected Boxes"
                : "Pothole Pixels"}
            </div>
            <div className="mt-1 font-mono text-lg font-semibold tabular-nums text-zinc-900">
              {isYolo && activeFrame.instance_count !== undefined
                ? activeFrame.instance_count
                : activeFrame.pothole_pixels.toLocaleString("en-US")}
            </div>
          </div>

          <div className="rounded-xl border border-zinc-200 bg-white p-3.5">
            <div className="text-[11px] font-medium text-zinc-500">Max / Mean Conf</div>
            <div className="mt-1 font-mono text-base font-semibold tabular-nums text-zinc-900">
              {(activeFrame.max_conf * 100).toFixed(1)}%{" "}
              <span className="text-xs font-normal text-zinc-400">
                / {(activeFrame.mean_conf * 100).toFixed(1)}%
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Live Frame Capture Result */}
      {analyzeError && (
        <div className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{analyzeError}</span>
        </div>
      )}

      {liveResult && (
        <div className="rounded-xl border border-zinc-200 bg-white p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-zinc-900">
                Live ONNX Frame Analysis · {liveResult.model} (t = {liveFrameTime?.toFixed(2)}s, thr ={" "}
                {liveResult.threshold.toFixed(2)})
              </h2>
              <p className="text-xs text-zinc-500">
                Captured directly from the active dashcam frame and evaluated live on FastAPI ONNX Runtime.
              </p>
            </div>
            <span className="rounded-md bg-zinc-100 px-2 py-1 font-mono text-xs font-medium text-zinc-800">
              {liveResult.latency_ms.toFixed(1)} ms
            </span>
          </div>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <img
              src={`data:image/png;base64,${liveResult.overlay_png_base64}`}
              alt="Live ONNX overlay"
              className={`w-full rounded-lg border border-zinc-200 bg-zinc-950 object-contain ${
                isPortrait ? "max-h-[420px]" : "aspect-video"
              }`}
            />
            <div className="flex flex-col justify-center space-y-2.5 text-sm">
              <div className="flex justify-between border-b border-zinc-100 pb-2">
                <span className="text-zinc-500">Detected Severity</span>
                <span className="font-semibold text-zinc-900">
                  {liveResult.metrics.severity}
                </span>
              </div>
              <div className="flex justify-between border-b border-zinc-100 pb-2">
                <span className="text-zinc-500">Area Coverage</span>
                <span className="font-mono font-semibold tabular-nums text-zinc-900">
                  {liveResult.metrics.coverage_pct.toFixed(2)}%
                </span>
              </div>
              <div className="flex justify-between border-b border-zinc-100 pb-2">
                <span className="text-zinc-500">
                  {liveResult.instance_count !== undefined ? "Instances" : "Pothole Pixels"}
                </span>
                <span className="font-mono font-semibold tabular-nums text-zinc-900">
                  {liveResult.instance_count !== undefined
                    ? liveResult.instance_count
                    : liveResult.metrics.pothole_pixels.toLocaleString("en-US")}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Peak Confidence</span>
                <span className="font-mono font-semibold tabular-nums text-zinc-900">
                  {(liveResult.metrics.max_confidence * 100).toFixed(1)}%
                </span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Video Summary Stats */}
      {telemetry && (
        <div className="rounded-xl border border-zinc-200 bg-white p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-zinc-900">
              Full-Clip Summary · {activeModelName} ({telemetry.total_frames} frames · {telemetry.width}×{telemetry.height})
            </h2>
            <span className="font-mono text-[11px] text-zinc-400">
              Avg ONNX CPU: {telemetry.mean_infer_ms.toFixed(1)} ms/frame
            </span>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <div className="rounded-lg bg-zinc-50 p-3 border border-zinc-100">
              <div className="text-[11px] text-zinc-500">Peak Coverage</div>
              <div className="mt-0.5 font-mono text-base font-semibold tabular-nums text-zinc-900">
                {telemetry.summary.max_coverage_pct.toFixed(2)}%
              </div>
            </div>
            <div className="rounded-lg bg-zinc-50 p-3 border border-zinc-100">
              <div className="text-[11px] text-zinc-500">Mean Coverage</div>
              <div className="mt-0.5 font-mono text-base font-semibold tabular-nums text-zinc-900">
                {telemetry.summary.mean_coverage_pct.toFixed(2)}%
              </div>
            </div>
            <div className="rounded-lg bg-zinc-50 p-3 border border-zinc-100">
              <div className="text-[11px] text-zinc-500">Frames w/ Defect</div>
              <div className="mt-0.5 font-mono text-base font-semibold tabular-nums text-zinc-900">
                {telemetry.summary.detected_frame_ratio_pct.toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="space-y-2">
            <div className="flex h-3 w-full overflow-hidden rounded-full bg-zinc-100">
              {(
                [
                  { key: "Clear", cls: "bg-emerald-500" },
                  { key: "Minor", cls: "bg-amber-400" },
                  { key: "Moderate", cls: "bg-orange-500" },
                  { key: "Severe", cls: "bg-red-600" },
                ] as const
              ).map(({ key, cls }) => {
                const count = telemetry.summary.severity_counts[key] ?? 0;
                const pct = (count / Math.max(totalSeverityFrames, 1)) * 100;
                return (
                  <div
                    key={key}
                    className={cls}
                    style={{ width: `${pct}%` }}
                    title={`${key}: ${count} frames (${pct.toFixed(1)}%)`}
                  />
                );
              })}
            </div>
            <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-zinc-600">
              {(
                [
                  { key: "Clear", dot: "bg-emerald-500" },
                  { key: "Minor", dot: "bg-amber-400" },
                  { key: "Moderate", dot: "bg-orange-500" },
                  { key: "Severe", dot: "bg-red-600" },
                ] as const
              ).map(({ key, dot }) => (
                <span key={key} className="inline-flex items-center gap-1.5 font-mono tabular-nums">
                  <span className={`h-2 w-2 rounded-full ${dot}`} />
                  {key}: {telemetry.summary.severity_counts[key]} frames
                </span>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
