export type SeverityLevel = "Clear" | "Minor" | "Moderate" | "Severe";

export type ModelMode = "rgb" | "multimodal" | "yolov8";

export interface PredictionMetrics {
  pothole_pixels: number;
  total_pixels: number;
  coverage_pct: number;
  max_confidence: number;
  mean_confidence: number;
  severity: SeverityLevel;
  width: number;
  height: number;
}

export interface PredictionResponse {
  model: string;
  latency_ms: number;
  threshold: number;
  used_tdisp?: boolean;
  instance_count?: number;
  metrics: PredictionMetrics;
  overlay_png_base64: string;
  mask_png_base64: string;
}

export interface HealthResponse {
  status: string;
  models_loaded: string[];
  hf_repo_id: string;
}

export interface SampleItem {
  id: string;
  filename: string;
  title: string;
  gt_coverage_pct: number;
  rgb_url: string;
  tdisp_url: string;
  label_url: string;
}

export interface VideoModelTrack {
  label: string;
  segmented_url: string;
  telemetry_url: string;
  max_coverage_pct: number;
  mean_coverage_pct: number;
}

export interface VideoDemoItem {
  id: string;
  title: string;
  subtitle: string;
  orientation: "landscape" | "portrait";
  duration_sec: number;
  width: number;
  height: number;
  fps: number;
  max_coverage_pct: number;
  mean_coverage_pct: number;
  raw_url: string;
  segmented_url: string;
  telemetry_url: string;
  models?: {
    rgb?: VideoModelTrack;
    multimodal?: VideoModelTrack;
    yolov8?: VideoModelTrack;
  };
}

export interface TelemetryFrame {
  frame: number;
  t: number;
  coverage_pct: number;
  pothole_pixels: number;
  max_conf: number;
  mean_conf: number;
  severity: SeverityLevel;
  instance_count?: number;
}

export interface VideoTelemetry {
  source_filename: string;
  model: string;
  threshold: number;
  fps: number;
  width: number;
  height: number;
  total_frames: number;
  duration_sec: number;
  mean_infer_ms: number;
  summary: {
    max_coverage_pct: number;
    mean_coverage_pct: number;
    detected_frame_ratio_pct: number;
    severity_counts: Record<SeverityLevel, number>;
  };
  frames: TelemetryFrame[];
}

export interface GroundTruthScores {
  iou: number;
  dice: number;
  precision: number;
  recall: number;
}

export interface BenchmarkRow {
  model: string;
  notebook: string;
  paramsM: number;
  testIoU: number;
  testDice: number;
  testPrecision: number;
  testRecall: number;
  stdIoU: number;
  pytorchCpuMs: number | null;
  highlight?: "best" | "single";
  role: string;
}
