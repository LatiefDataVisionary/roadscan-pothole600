"use client";

import { useCallback, useEffect, useState } from "react";
import { BarChart3, Film, RefreshCw, ScanSearch } from "lucide-react";
import { checkBackendHealth, getApiBaseUrl } from "@/lib/api";
import { BenchmarksView } from "./BenchmarksView";
import { ImageLab } from "./ImageLab";
import { VideoInspector } from "./VideoInspector";

type ActiveTab = "lab" | "video" | "benchmarks";

const NAV_ITEMS: { id: ActiveTab; label: string; shortLabel: string; icon: typeof ScanSearch }[] = [
  { id: "lab", label: "Image Lab", shortLabel: "Lab", icon: ScanSearch },
  { id: "video", label: "Video Inspector", shortLabel: "Video", icon: Film },
  { id: "benchmarks", label: "Benchmarks", shortLabel: "Stats", icon: BarChart3 },
];

export function RoadScanApp() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("lab");
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [checking, setChecking] = useState(false);
  const [displayApiUrl, setDisplayApiUrl] = useState<string>("http://127.0.0.1:7860");

  useEffect(() => {
    setDisplayApiUrl(getApiBaseUrl());
  }, []);

  const pollHealth = useCallback(async () => {
    setChecking(true);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    try {
      await checkBackendHealth(controller.signal);
      setApiOnline(true);
    } catch {
      setApiOnline(false);
    } finally {
      clearTimeout(timer);
      setChecking(false);
    }
  }, []);

  useEffect(() => {
    pollHealth();
  }, [pollHealth]);

  return (
    <div className="min-h-screen flex flex-col bg-[#fafafa]">
      {/* Sticky Top Header */}
      <header className="sticky top-0 z-30 border-b border-zinc-200 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          {/* Brand mark */}
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-zinc-900 text-white">
              <span className="h-2.5 w-2.5 rounded-sm bg-red-500" />
            </div>
            <div className="flex items-baseline gap-2 truncate">
              <span className="text-sm font-semibold tracking-tight text-zinc-900">
                RoadScan
              </span>
              <span className="hidden font-mono text-[11px] text-zinc-400 sm:inline">
                Pothole-600
              </span>
            </div>
          </div>

          {/* Desktop Navigation Tabs */}
          <nav
            aria-label="Primary"
            className="hidden items-center gap-1 rounded-lg bg-zinc-100 p-1 md:flex"
          >
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setActiveTab(id)}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? "bg-white text-zinc-900 shadow-sm"
                      : "text-zinc-600 hover:text-zinc-900"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {label}
                </button>
              );
            })}
          </nav>

          {/* Backend Health Status Pill */}
          <button
            type="button"
            onClick={pollHealth}
            title={`Backend: ${displayApiUrl} (click to re-check)`}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-full border border-zinc-200 bg-white px-2.5 py-1 text-[11px] font-medium text-zinc-700 transition hover:bg-zinc-50"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                apiOnline === null
                  ? "bg-zinc-300 animate-pulse"
                  : apiOnline
                  ? "bg-emerald-500"
                  : "bg-red-500"
              }`}
            />
            <span className="hidden sm:inline">
              {apiOnline === null
                ? "Checking..."
                : apiOnline
                ? "ONNX Online"
                : "API Offline"}
            </span>
            <span className="sm:hidden">
              {apiOnline === null ? "..." : apiOnline ? "Live" : "Offline"}
            </span>
            {checking && <RefreshCw className="h-3 w-3 animate-spin text-zinc-400" />}
          </button>
        </div>
      </header>

      {/* Main Content Container */}
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 pb-24 sm:px-6 md:pb-12">
        {activeTab === "lab" && (
          <ImageLab apiOnline={apiOnline} onRetryHealth={pollHealth} />
        )}
        {activeTab === "video" && <VideoInspector onRetryHealth={pollHealth} />}
        {activeTab === "benchmarks" && <BenchmarksView />}
      </main>

      {/* Desktop Footer */}
      <footer className="hidden border-t border-zinc-200 bg-white md:block">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-6 py-4 text-[11px] text-zinc-500">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span>
              RoadScan ·{" "}
              <a
                href="https://sites.google.com/view/pothole-600/dataset"
                target="_blank"
                rel="noopener noreferrer"
                className="underline decoration-zinc-300 underline-offset-2 hover:text-zinc-900"
              >
                Pothole-600
              </a>{" "}
              · Universitas Teknologi Yogyakarta (2026)
            </span>
            <span className="text-zinc-300">|</span>
            <a
              href="https://github.com/LatiefDataVisionary/roadscan-pothole600"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-zinc-900 underline decoration-zinc-300 underline-offset-2"
            >
              GitHub
            </a>
            <a
              href="https://huggingface.co/latief18/pothole600-onnx-segmentation"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-zinc-900 underline decoration-zinc-300 underline-offset-2"
            >
              HF Models
            </a>
          </div>
          <a
            href={`${displayApiUrl}/health`}
            target="_blank"
            rel="noopener noreferrer"
            className="font-mono text-zinc-400 underline decoration-zinc-200 underline-offset-2 hover:text-zinc-800"
          >
            Endpoint: {displayApiUrl}
          </a>
        </div>
      </footer>

      {/* Mobile Fixed Bottom Navigation Bar */}
      <nav
        aria-label="Mobile Navigation"
        className="pb-safe fixed inset-x-0 bottom-0 z-30 border-t border-zinc-200 bg-white/95 backdrop-blur-md md:hidden"
      >
        <div className="grid grid-cols-3">
          {NAV_ITEMS.map(({ id, shortLabel, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`flex flex-col items-center justify-center gap-0.5 py-2.5 text-[11px] font-medium transition ${
                  active ? "text-zinc-900" : "text-zinc-400"
                }`}
              >
                <Icon className={`h-4 w-4 ${active ? "text-red-600" : ""}`} />
                <span>{shortLabel}</span>
              </button>
            );
          })}
        </div>
      </nav>
    </div>
  );
}
