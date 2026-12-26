"use client";

import { useMemo, useState } from "react";
import { ArrowUpDown, Cpu, Database, ExternalLink, Layers } from "lucide-react";
import { BENCHMARK_MODELS, ONNX_DEPLOYMENT_STATS, TEAM_MEMBERS } from "@/lib/data";

type SortKey = "testIoU" | "testDice" | "testPrecision" | "testRecall" | "paramsM";

const METRIC_LABELS: Record<Exclude<SortKey, "paramsM">, string> = {
  testIoU: "Test IoU",
  testDice: "Test Dice (F1)",
  testPrecision: "Precision",
  testRecall: "Recall",
};

export function BenchmarksView() {
  const [chartMetric, setChartMetric] = useState<Exclude<SortKey, "paramsM">>("testIoU");
  const [sortKey, setSortKey] = useState<SortKey>("testIoU");
  const [sortDesc, setSortDesc] = useState(true);

  const sortedModels = useMemo(() => {
    return [...BENCHMARK_MODELS].sort((a, b) =>
      sortDesc ? b[sortKey] - a[sortKey] : a[sortKey] - b[sortKey]
    );
  }, [sortKey, sortDesc]);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) setSortDesc((d) => !d);
    else {
      setSortKey(key);
      setSortDesc(key !== "paramsM");
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-zinc-900 sm:text-2xl">
          Research Benchmarks
        </h1>
        <p className="text-sm text-zinc-500">
          Quantitative evaluation across 6 architectures and 2 soft-voting ensembles on the official{" "}
          <a
            href="https://sites.google.com/view/pothole-600/dataset"
            target="_blank"
            rel="noopener noreferrer"
            className="font-medium text-zinc-700 underline decoration-zinc-300 underline-offset-2 hover:text-zinc-900"
          >
            Pothole-600
          </a>{" "}
          test partition (180 triplets).
        </p>
      </div>

      {/* Headline Experiment Summary */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-xl border border-zinc-200 bg-white p-4">
          <div className="inline-flex items-center gap-1.5 text-[11px] font-medium text-zinc-500">
            <Database className="h-3.5 w-3.5 text-zinc-400" />
            Dataset Split
          </div>
          <div className="mt-1.5 font-mono text-lg font-semibold tabular-nums text-zinc-900">
            240 / 180 / 180
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">
            600 triplets · 384×384 px
          </div>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-4">
          <div className="inline-flex items-center gap-1.5 text-[11px] font-medium text-zinc-500">
            <Layers className="h-3.5 w-3.5 text-zinc-400" />
            Best Single Model
          </div>
          <div className="mt-1.5 font-mono text-lg font-semibold tabular-nums text-zinc-900">
            0.7953 <span className="text-xs font-normal text-zinc-400">IoU</span>
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">
            U-Net ResNet-34 (RGB + TDisp_G)
          </div>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-4">
          <div className="inline-flex items-center gap-1.5 text-[11px] font-medium text-zinc-500">
            <Layers className="h-3.5 w-3.5 text-zinc-400" />
            Best Ensemble
          </div>
          <div className="mt-1.5 font-mono text-lg font-semibold tabular-nums text-zinc-900">
            0.7972 <span className="text-xs font-normal text-zinc-400">IoU</span>
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">
            Ensemble_Weighted_Top3 (Dice 0.8808)
          </div>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-4">
          <div className="inline-flex items-center gap-1.5 text-[11px] font-medium text-zinc-500">
            <Cpu className="h-3.5 w-3.5 text-zinc-400" />
            ONNX Speedup (CPU)
          </div>
          <div className="mt-1.5 font-mono text-lg font-semibold tabular-nums text-zinc-900">
            3.8× – 15.3×
          </div>
          <div className="mt-0.5 text-[11px] text-zinc-400">
            157.9 ms (RGB) · 268.1 ms (4-Ch)
          </div>
        </div>
      </div>

      {/* Horizontal Bar Chart */}
      <div className="rounded-xl border border-zinc-200 bg-white p-4 sm:p-5 space-y-4">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-sm font-semibold text-zinc-900">
              Model Performance Comparison
            </h2>
            <p className="text-xs text-zinc-500">
              Source: nb05_all_models_comparison.csv (Test partition, threshold 0.50)
            </p>
          </div>
          <div className="flex flex-wrap gap-1 rounded-lg bg-zinc-100 p-1">
            {(Object.keys(METRIC_LABELS) as Exclude<SortKey, "paramsM">[]).map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setChartMetric(k)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                  chartMetric === k
                    ? "bg-white text-zinc-900 shadow-sm"
                    : "text-zinc-600 hover:text-zinc-900"
                }`}
              >
                {METRIC_LABELS[k]}
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-2.5">
          {BENCHMARK_MODELS.map((row) => {
            const val = row[chartMetric];
            const pct = Math.max(0, Math.min(100, val * 100));
            const isDeployed =
              row.model === "UNet_ResNet34_4Ch_RGB_TDispG" ||
              row.model === "DeepLabV3P_EffNetB2";
            const isTop = row.highlight === "best";

            return (
              <div key={row.model} className="space-y-1">
                <div className="flex items-baseline justify-between gap-2 text-xs">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="truncate font-mono font-medium text-zinc-800">
                      {row.model}
                    </span>
                    {isDeployed && (
                      <span className="hidden shrink-0 rounded bg-red-50 px-1.5 py-0.5 text-[10px] font-medium text-red-700 border border-red-200 sm:inline">
                        Deployed ONNX
                      </span>
                    )}
                    {isTop && (
                      <span className="hidden shrink-0 rounded bg-zinc-900 px-1.5 py-0.5 text-[10px] font-medium text-white sm:inline">
                        Top Score
                      </span>
                    )}
                  </div>
                  <span className="font-mono font-semibold tabular-nums text-zinc-900 shrink-0">
                    {val.toFixed(4)}
                  </span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-zinc-100">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      isDeployed
                        ? "bg-red-600"
                        : isTop
                        ? "bg-zinc-900"
                        : "bg-zinc-400"
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Full Sortable Table */}
      <div className="rounded-xl border border-zinc-200 bg-white overflow-hidden">
        <div className="border-b border-zinc-200 px-4 py-3.5 sm:px-5">
          <h2 className="text-sm font-semibold text-zinc-900">
            Complete Test-Set Metrics Table
          </h2>
          <p className="text-xs text-zinc-500">
            Click column headers to sort. Highlighted rows are deployed live in this web app.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[680px] text-left text-xs">
            <thead className="bg-zinc-50 text-[11px] font-semibold uppercase tracking-wide text-zinc-500 border-b border-zinc-200">
              <tr>
                <th className="px-4 py-2.5 sm:px-5">Model</th>
                <th className="px-3 py-2.5">Notebook</th>
                {(
                  [
                    { key: "paramsM", label: "Params" },
                    { key: "testIoU", label: "IoU" },
                    { key: "testDice", label: "Dice" },
                    { key: "testPrecision", label: "Precision" },
                    { key: "testRecall", label: "Recall" },
                  ] as { key: SortKey; label: string }[]
                ).map((col) => (
                  <th key={col.key} className="px-3 py-2.5">
                    <button
                      type="button"
                      onClick={() => handleSort(col.key)}
                      className="inline-flex items-center gap-1 hover:text-zinc-900"
                    >
                      {col.label}
                      <ArrowUpDown className="h-3 w-3 opacity-60" />
                    </button>
                  </th>
                ))}
                <th className="px-4 py-2.5 text-right sm:px-5">Std IoU</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-100">
              {sortedModels.map((row) => {
                const isDeployed =
                  row.model === "UNet_ResNet34_4Ch_RGB_TDispG" ||
                  row.model === "DeepLabV3P_EffNetB2";
                return (
                  <tr
                    key={row.model}
                    className={
                      isDeployed ? "bg-red-50/40" : "hover:bg-zinc-50/80"
                    }
                  >
                    <td className="px-4 py-2.5 sm:px-5">
                      <div className="font-mono font-medium text-zinc-900">
                        {row.model}
                      </div>
                      <div className="text-[11px] text-zinc-500">{row.role}</div>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-zinc-500">
                      {row.notebook}
                    </td>
                    <td className="px-3 py-2.5 font-mono tabular-nums text-zinc-700">
                      {row.paramsM.toFixed(2)}M
                    </td>
                    <td className="px-3 py-2.5 font-mono font-semibold tabular-nums text-zinc-900">
                      {row.testIoU.toFixed(4)}
                    </td>
                    <td className="px-3 py-2.5 font-mono tabular-nums text-zinc-700">
                      {row.testDice.toFixed(4)}
                    </td>
                    <td className="px-3 py-2.5 font-mono tabular-nums text-zinc-700">
                      {row.testPrecision.toFixed(4)}
                    </td>
                    <td className="px-3 py-2.5 font-mono tabular-nums text-zinc-700">
                      {row.testRecall.toFixed(4)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-zinc-500 sm:px-5">
                      ±{row.stdIoU.toFixed(4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* ONNX Runtime Deployment Cards */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {ONNX_DEPLOYMENT_STATS.map((m) => (
          <div
            key={m.file}
            className="rounded-xl border border-zinc-200 bg-white p-4 space-y-3"
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <h3 className="font-mono text-xs font-semibold text-zinc-900">
                  {m.name}
                </h3>
                <p className="mt-0.5 font-mono text-[11px] text-zinc-400">
                  {m.file} · {m.sizeMb} MB
                </p>
              </div>
              <span className="rounded-md bg-emerald-50 border border-emerald-200 px-2 py-0.5 font-mono text-xs font-semibold text-emerald-800">
                {m.speedup} faster
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2 pt-1 text-xs">
              <div className="rounded-lg bg-zinc-50 p-2.5 border border-zinc-100">
                <div className="text-[10px] text-zinc-500">Input Tensor</div>
                <div className="mt-0.5 font-mono text-[11px] font-medium text-zinc-900">
                  {m.inputShape}
                </div>
              </div>
              <div className="rounded-lg bg-zinc-50 p-2.5 border border-zinc-100">
                <div className="text-[10px] text-zinc-500">PyTorch CPU</div>
                <div className="mt-0.5 font-mono text-[11px] font-medium tabular-nums text-zinc-700">
                  {m.pytorchCpuMs.toFixed(1)} ms
                </div>
              </div>
              <div className="rounded-lg bg-zinc-50 p-2.5 border border-zinc-100">
                <div className="text-[10px] text-zinc-500">ONNX CPU</div>
                <div className="mt-0.5 font-mono text-[11px] font-semibold tabular-nums text-red-700">
                  {m.onnxCpuMs.toFixed(1)} ms
                </div>
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Team & Academic Attribution */}
      <div className="rounded-xl border border-zinc-200 bg-white p-4 sm:p-5 space-y-4">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div>
            <h2 className="text-sm font-semibold text-zinc-900">
              Universitas Teknologi Yogyakarta
            </h2>
            <p className="mt-0.5 text-xs text-zinc-500">
              Program Studi Sains Data · Fakultas Sains &amp; Teknologi · Convolutional Neural Network (2026)
            </p>
            <p className="mt-1 font-mono text-[11px] text-zinc-500">
              Model Repo:{" "}
              <a
                href="https://huggingface.co/latief18/pothole600-onnx-segmentation"
                target="_blank"
                rel="noopener noreferrer"
                className="underline decoration-zinc-300 underline-offset-2 hover:text-zinc-900"
              >
                latief18/pothole600-onnx-segmentation
              </a>
            </p>
          </div>
          <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2 sm:gap-x-6">
            {TEAM_MEMBERS.map((member) => (
              <div key={member.npm} className="text-xs">
                <span className="font-medium text-zinc-800">{member.name}</span>{" "}
                <span className="font-mono text-[11px] text-zinc-400">
                  ({member.npm})
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Clickable Dataset, Code & Model Links */}
        <div className="border-t border-zinc-100 pt-3.5">
          <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
            Dataset, Source Code &amp; Model Links
          </div>
          <div className="flex flex-wrap gap-2">
            {[
              {
                label: "Pothole-600 Official Dataset",
                href: "https://sites.google.com/view/pothole-600/dataset",
              },
              {
                label: "Pothole-600 GitHub Mirror",
                href: "https://github.com/large-road-damage-datalake/pothole600-segmentation",
              },
              {
                label: "GitHub Repository",
                href: "https://github.com/LatiefDataVisionary/roadscan-pothole600",
              },
              {
                label: "Hugging Face Model Hub",
                href: "https://huggingface.co/latief18/pothole600-onnx-segmentation",
              },
              {
                label: "Hugging Face API Space",
                href: "https://latief18-roadscan-pothole600-api.hf.space/health",
              },
              {
                label: "YOLOv8s-seg Weights",
                href: "https://huggingface.co/keremberke/yolov8s-pothole-segmentation",
              },
            ].map((item) => (
              <a
                key={item.href}
                href={item.href}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-zinc-50 px-3 py-1.5 text-xs font-medium text-zinc-700 transition hover:border-zinc-400 hover:bg-white hover:text-zinc-900"
              >
                {item.label}
                <ExternalLink className="h-3 w-3 text-zinc-400" />
              </a>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
