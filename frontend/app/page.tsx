
"use client";

import { useEffect, useState } from "react";

const API =
  process.env.NEXT_PUBLIC_API_BASE_URL ||
  "http://localhost:8000";

type Mode = "nano" | "medium" | "compare";

type Detection = {
  label: string;
  confidence: number;
  bbox: number[];
  polygon?: number[][];
};

type Analysis = {
  id: number;
  filename: string;
  created_at: string;
  mode: string;
  model_id?: string | null;
  model_name?: string | null;
  total_detections: number;
  inference_ms?: number | null;
  annotated_image_url: string;
};

type Result = Analysis & {
  model: string;
  device: string;
  confidence_threshold: number;
  mean_confidence: number;
  inference_ms: number;
  processing_ms: number;
  prediction_ms: number;
  model_load_ms: number;
  detections: Detection[];
};

type Comparison = {
  mode: "comparison";
  comparison_id: string;
  comparison_ms: number;
  nano: Result;
  medium: Result;
  metrics: {
    detection_difference: number;
    confidence_difference: number;
    inference_difference_ms: number;
    medium_latency_ratio: number | null;
  };
};

type ModelStatus = {
  device: string;
  gpu: string | null;
  model_loaded: boolean;
  active_model: string | null;
  available_models: {
    id: string;
    name: string;
    available: boolean;
    loaded: boolean;
    size_mb: number;
  }[];
};

type Summary = {
  analyses: number;
  detections: number;
  comparisons: number;
  model: ModelStatus;
};

type BenchmarkRow = Record<
  string,
  string | number | null
>;

type Benchmarks = {
  evaluation: BenchmarkRow[] | null;
  training: BenchmarkRow[] | null;
  cloud_gpu: BenchmarkRow[] | null;
  local_gpu: BenchmarkRow[] | null;
};

const MODES: {
  id: Mode;
  title: string;
  description: string;
}[] = [
  {
    id: "nano",
    title: "YOLO26 Nano",
    description: "Speed-focused segmentation"
  },
  {
    id: "medium",
    title: "YOLO26 Medium",
    description: "Higher measured test mAP"
  },
  {
    id: "compare",
    title: "Compare models",
    description: "Same image, both models"
  }
];

function formatNumber(
  value: unknown,
  digits = 2,
  multiplier = 1,
  suffix = ""
) {
  if (
    value === null ||
    value === undefined ||
    value === ""
  ) return "—";

  const n = Number(value);

  return Number.isFinite(n)
    ? `${(n * multiplier).toFixed(digits)}${suffix}`
    : "—";
}

async function getJSON<T>(path: string): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    cache: "no-store"
  });

  if (!response.ok) {
    throw new Error(`Request failed: ${path}`);
  }

  return response.json();
}

export default function Home() {
  const [mode, setMode] = useState<Mode>("compare");
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [results, setResults] = useState<Result[]>([]);
  const [comparison, setComparison] =
    useState<Comparison | null>(null);

  const [history, setHistory] = useState<Analysis[]>([]);
  const [summary, setSummary] =
    useState<Summary | null>(null);

  const [benchmarks, setBenchmarks] =
    useState<Benchmarks | null>(null);

  const [confidence, setConfidence] = useState(0.35);
  const [busy, setBusy] = useState(false);
  const [connected, setConnected] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");
  const [benchmarkError, setBenchmarkError] = useState("");
  const [historyFilter, setHistoryFilter] = useState("all");

  async function refresh() {
    try {
      const [h, s] = await Promise.all([
        getJSON<Analysis[]>("/api/history?limit=100"),
        getJSON<Summary>("/api/summary")
      ]);

      setHistory(h);
      setSummary(s);
      setConnected(true);
    } catch {
      setConnected(false);
      setError("Backend unavailable. Check FastAPI on port 8000.");
    }
  }

  async function refreshBenchmarks() {
    try {
      setBenchmarks(
        await getJSON<Benchmarks>("/api/benchmarks")
      );
      setBenchmarkError("");
    } catch {
      setBenchmarkError("Benchmark data unavailable.");
    }
  }

  useEffect(() => {
    refresh();
    refreshBenchmarks();
  }, []);

  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }

    const url = URL.createObjectURL(file);
    setPreview(url);

    return () => URL.revokeObjectURL(url);
  }, [file]);

  function chooseFile(f?: File) {
    if (!f || busy) return;

    if (!["image/jpeg", "image/png", "image/webp"].includes(f.type)) {
      setError("Select a JPG, PNG or WEBP image.");
      return;
    }

    if (!f.size || f.size > 15 * 1024 * 1024) {
      setError("Select a non-empty image below 15 MB.");
      return;
    }

    setFile(f);
    setResults([]);
    setComparison(null);
    setError("");
  }

  const model = summary?.model;

  const available = (id: string) =>
    model?.available_models?.some(
      m => m.id === id && m.available
    ) ?? false;

  const ready =
    connected &&
    (mode === "compare"
      ? available("nano") && available("medium")
      : available(mode));

  async function analyze() {
    if (!file || busy || !ready) return;

    setBusy(true);
    setError("");
    setResults([]);
    setComparison(null);

    const data = new FormData();
    data.append("file", file);
    data.append("confidence", String(confidence));

    if (mode !== "compare") {
      data.append("model_id", mode);
    }

    try {
      const response = await fetch(
        `${API}${mode === "compare"
          ? "/api/compare"
          : "/api/analyze"}`,
        {
          method: "POST",
          body: data
        }
      );

      const payload = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof payload.detail === "string"
            ? payload.detail
            : "Analysis failed."
        );
      }

      if (mode === "compare") {
        const result = payload as Comparison;
        setComparison(result);
        setResults([result.nano, result.medium]);
      } else {
        setResults([payload as Result]);
      }

      await refresh();

    } catch (e) {
      setError(
        e instanceof Error
          ? e.message
          : "Unable to analyze image."
      );
    } finally {
      setBusy(false);
    }
  }

  function reset() {
    setFile(null);
    setResults([]);
    setComparison(null);
    setError("");
  }

  const filteredHistory = history.filter(
    item =>
      historyFilter === "all" ||
      (item.model_id || "legacy") === historyFilter
  );

  return (
    <main className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brandMark">OV</div>
          <div>
            <b>OCEANVISION</b>
            <small>AI MONITORING</small>
          </div>
        </div>

        <div className="navLabel">WORKSPACE</div>

        <a className="nav" href="#overview">Overview</a>
        <a className="nav" href="#analysis">Image analysis</a>
        <a className="nav" href="#benchmarks">Model laboratory</a>
        <a className="nav" href="#history">Analysis history</a>
        <a className="nav" href={`${API}/api/export.csv`}>
          Export reports
        </a>

        <div className="sidebarModel">
          <small>INFERENCE ENGINE</small>
          <b>OceanVision V3</b>
          <span>YOLO26n-seg / YOLO26m-seg</span>
          <span>Dual-model segmentation</span>
          <span>
            Active: {model?.active_model || "None"}
          </span>
        </div>

        <div className="sideBottom">
          <div className="avatar">OV</div>
          <div>
            <b>Research workspace</b>
            <small>Portfolio prototype</small>
          </div>
        </div>
      </aside>

      <section className="main" id="overview">
        <header className="topbar">
          <div>
            <div className="eyebrow">
              MARINE INTELLIGENCE / MODEL LABORATORY
            </div>
            <h1>Monitoring overview</h1>
          </div>

          <div className={`status ${connected ? "live" : "offline"}`}>
            <i />
            {connected ? "Backend online" : "Backend offline"}
          </div>
        </header>

        <div className="intro">
          <div>
            <div className="eyebrow">OCEANVISION AI / V3</div>
            <h2>Observe. Compare. Evaluate.</h2>
            <p>
              Underwater instance segmentation with comparative
              model evaluation and hardware benchmarking.
            </p>
          </div>
          <div className="versionTag">DUAL MODEL ENGINE</div>
        </div>

        <div className="metrics">
          <Metric
            label="MODEL ANALYSES"
            value={summary?.analyses ?? "—"}
            note="Includes historical records"
          />
          <Metric
            label="TOTAL PREDICTIONS"
            value={summary?.detections ?? "—"}
            note="Not a unique fish count"
          />
          <Metric
            label="COMPARISONS"
            value={summary?.comparisons ?? "—"}
            note="Completed dual-model runs"
          />
          <Metric
            label="COMPUTE DEVICE"
            value={
              !connected
                ? "—"
                : model?.device.startsWith("cuda")
                ? "GPU"
                : "CPU"
            }
            note={model?.gpu || model?.device || "Offline"}
          />
        </div>

        <section className="panel" id="analysis">
          <div className="panelHead">
            <div>
              <span className="eyebrow">COMPUTER VISION</span>
              <h3>New image analysis</h3>
            </div>
            <span className="step">01 / ANALYZE</span>
          </div>

          <div className="modeGrid">
            {MODES.map(item => (
              <button
                key={item.id}
                className={`modeCard ${mode === item.id ? "selected" : ""}`}
                disabled={busy}
                aria-pressed={mode === item.id}
                onClick={() => {
                  setMode(item.id);
                  setResults([]);
                  setComparison(null);
                }}
              >
                <b>{item.title}</b>
                <small>{item.description}</small>
              </button>
            ))}
          </div>

          <div className="settings">
            <div className="confidenceControl">
              <div className="controlHeader">
                <label htmlFor="confidence">
                  Confidence threshold
                </label>
                <strong>{Math.round(confidence * 100)}%</strong>
              </div>

              <input
                id="confidence"
                type="range"
                min="0.10"
                max="0.95"
                step="0.05"
                value={confidence}
                disabled={busy}
                onChange={e => setConfidence(Number(e.target.value))}
              />

              <div className="rangeLabels">
                <span>More detections</span>
                <span>Stricter filtering</span>
              </div>
            </div>

            <div className="modelInfo">
              <small>SELECTED ENGINE</small>
              <b>{MODES.find(m => m.id === mode)?.title}</b>
              <span>{ready ? "Ready" : "Unavailable"}</span>
            </div>
          </div>

          <label
            className={`dropzone ${dragging ? "dragging" : ""}`}
            onDragOver={e => {
              e.preventDefault();
              if (!busy) setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={e => {
              e.preventDefault();
              setDragging(false);
              chooseFile(e.dataTransfer.files[0]);
            }}
          >
            {preview ? (
              <img src={preview} alt="Original underwater image" />
            ) : (
              <div className="dropInner">
                <div className="uploadIcon">+</div>
                <b>Upload underwater imagery</b>
                <span>Drag and drop or browse files</span>
                <span>JPG, PNG, WEBP / Max 15 MB</span>
              </div>
            )}

            <input
              type="file"
              aria-label="Upload underwater image"
              accept="image/jpeg,image/png,image/webp"
              disabled={busy}
              onChange={e => {
                chooseFile(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
          </label>

          <div className="uploadActions">
            <span>{file?.name || "No image selected"}</span>

            <div className="buttonGroup">
              <button
                className="secondaryButton"
                disabled={busy}
                onClick={reset}
              >
                Reset
              </button>

              <button
                className="primaryButton"
                disabled={!file || busy || !ready}
                onClick={analyze}
              >
                {busy
                  ? "Processing..."
                  : mode === "compare"
                  ? "Compare both models"
                  : "Run segmentation"}
              </button>
            </div>
          </div>

          {error && (
            <div className="error" role="alert">
              {error}
              <button onClick={() => {
                setError("");
                refresh();
              }}>
                Refresh connection
              </button>
            </div>
          )}

          {busy && (
            <div className="dropInner" role="status">
              <div className="spinner" />
              <b>Running segmentation...</b>
              <span>
                Model initialization may increase first-run latency.
              </span>
            </div>
          )}

          {results.length > 0 && (
            <div className="resultBlock">
              <div className="panelHead">
                <div>
                  <span className="eyebrow">INFERENCE REPORT</span>
                  <h3>Segmentation results</h3>
                </div>
                <span className="resultTag">COMPLETE</span>
              </div>

              <div className={`comparisonGrid ${
                results.length === 1 ? "singleResult" : ""
              }`}>
                {results.map(result => (
                  <ResultCard key={result.id} result={result} />
                ))}
              </div>

              {comparison && (
                <div className="resultBlock">
                  <h3>Comparison summary</h3>
                  <div className="metrics">
                    <Metric
                      label="DETECTION DIFFERENCE"
                      value={comparison.metrics.detection_difference}
                      note="Medium minus Nano"
                    />
                    <Metric
                      label="INFERENCE DIFFERENCE"
                      value={formatNumber(
                        comparison.metrics.inference_difference_ms,
                        2, 1, " ms"
                      )}
                      note="Medium minus Nano"
                    />
                    <Metric
                      label="LATENCY RATIO"
                      value={formatNumber(
                        comparison.metrics.medium_latency_ratio,
                        2, 1, "×"
                      )}
                      note="Medium / Nano"
                    />
                    <Metric
                      label="COMPARISON TIME"
                      value={formatNumber(
                        comparison.comparison_ms,
                        2, 0.001, " s"
                      )}
                      note="Backend comparison duration"
                    />
                  </div>
                </div>
              )}

              <p className="notice">
                Detection confidence and additional predictions
                do not establish accuracy. Predictions may contain
                missed fish and false positives. Single-image
                timings may include initialization effects.
              </p>
            </div>
          )}
        </section>

        <section className="panel sectionGap" id="benchmarks">
          <div className="panelHead">
            <div>
              <span className="eyebrow">MODEL PERFORMANCE</span>
              <h3>Model comparison laboratory</h3>
            </div>
            <button
              className="secondaryButton"
              onClick={refreshBenchmarks}
            >
              Refresh
            </button>
          </div>

          {benchmarkError && (
            <div className="error">{benchmarkError}</div>
          )}

          <h4>Held-out test evaluation</h4>
          <p className="evaluationNote">
            {benchmarks?.evaluation?.[0]?.test_images ?? "—"} images /
            {" "}
            {benchmarks?.evaluation?.[0]?.test_annotations ?? "—"}
            {" "}annotated instances.
            These are dataset metrics, not live image accuracy.
          </p>

          <BenchmarkTable
            rows={benchmarks?.evaluation}
            fields={[
              ["mask_precision", "Mask precision", 100, "%"],
              ["mask_recall", "Mask recall", 100, "%"],
              ["mask_map50", "Mask mAP@50", 100, "%"],
              ["mask_map50_95", "Mask mAP@50–95", 100, "%"],
              ["box_precision", "Box precision", 100, "%"],
              ["box_recall", "Box recall", 100, "%"],
              ["box_map50", "Box mAP@50", 100, "%"],
              ["box_map50_95", "Box mAP@50–95", 100, "%"],
              ["model_size_mb", "Model size", 1, " MB"]
            ]}
          />

          <div className="benchmarkGrid">
            <BenchmarkChart
              title="Mask mAP@50–95"
              rows={benchmarks?.evaluation}
              field="mask_map50_95"
              multiplier={100}
              suffix="%"
              maximum={100}
            />
            <BenchmarkChart
              title="Training duration"
              rows={benchmarks?.training}
              field="training_time_minutes"
              suffix=" min"
            />
            <BenchmarkChart
              title="Tesla T4 mean inference"
              rows={benchmarks?.cloud_gpu}
              field="mean_inference_ms"
              suffix=" ms"
            />
            <BenchmarkChart
              title="GTX 1650 mean inference"
              rows={benchmarks?.local_gpu}
              field="mean_inference_ms"
              suffix=" ms"
            />
          </div>

          <h4>Training comparison</h4>
          <BenchmarkTable
            rows={benchmarks?.training}
            fields={[
              ["completed_epochs", "Completed epochs", 1, ""],
              ["training_time_minutes", "Training time", 1, " min"],
              ["average_epoch_seconds", "Average epoch", 1, " s"],
              ["peak_gpu_allocated_gb", "Peak allocated", 1, " GiB"],
              ["peak_gpu_reserved_gb", "Peak reserved", 1, " GiB"]
            ]}
          />

          <h4>Tesla T4 — cloud GPU benchmark</h4>
          <p className="evaluationNote">
            Single-image inference using 50 test images,
            repeated three times per model.
          </p>
          <BenchmarkTable
            rows={benchmarks?.cloud_gpu}
            fields={[
              ["mean_inference_ms", "Mean inference", 1, " ms"],
              ["p95_inference_ms", "P95 inference", 1, " ms"],
              ["mean_pipeline_ms", "Mean pipeline", 1, " ms"],
              ["estimated_images_per_second", "Estimated images/s", 1, ""],
              ["peak_gpu_allocated_gb", "Peak allocated", 1, " GiB"],
              ["peak_gpu_reserved_gb", "Peak reserved", 1, " GiB"]
            ]}
          />

          <h4>GTX 1650 — local GPU feasibility</h4>
          <p className="evaluationNote">
            Synthetic 640 × 640 image, 20 measured predictions
            per model after warm-up. Not directly comparable
            with the real-image cloud benchmark.
          </p>
          <BenchmarkTable
            rows={benchmarks?.local_gpu}
            fields={[
              ["mean_inference_ms", "Mean inference", 1, " ms"],
              ["median_inference_ms", "Median inference", 1, " ms"],
              ["p95_inference_ms", "P95 inference", 1, " ms"],
              ["mean_pipeline_ms", "Mean pipeline", 1, " ms"],
              ["peak_gpu_allocated_gib", "Peak allocated", 1, " GiB"],
              ["peak_gpu_reserved_gib", "Peak reserved", 1, " GiB"]
            ]}
          />

          <p className="notice">
            GPU memory figures describe PyTorch allocator memory,
            not total GPU usage. Estimated throughput is not
            measured video FPS.
          </p>
        </section>

        <section className="panel sectionGap" id="history">
          <div className="panelHead">
            <div>
              <span className="eyebrow">OBSERVATION LOG</span>
              <h3>Analysis history</h3>
            </div>
            <a href={`${API}/api/export.csv`}>Export CSV</a>
          </div>

          <div className="historyControls">
            <label htmlFor="historyFilter">Filter model</label>
            <select
              id="historyFilter"
              value={historyFilter}
              onChange={e => setHistoryFilter(e.target.value)}
            >
              <option value="all">All models</option>
              <option value="nano">Nano</option>
              <option value="medium">Medium</option>
              <option value="legacy">Legacy records</option>
            </select>
          </div>

          {filteredHistory.length === 0 ? (
            <div className="empty">No matching analyses.</div>
          ) : (
            <div className="tableWrap">
              <table>
                <thead>
                  <tr>
                    <th>Image</th>
                    <th>Model</th>
                    <th>Predictions</th>
                    <th>Inference</th>
                    <th>Date</th>
                    <th>Output</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredHistory.map(item => (
                    <tr key={item.id}>
                      <td>{item.filename}</td>
                      <td>{item.model_name || "Legacy"}</td>
                      <td>{item.total_detections}</td>
                      <td>{formatNumber(item.inference_ms, 2, 1, " ms")}</td>
                      <td>{new Date(item.created_at).toLocaleString()}</td>
                      <td>
                        <a
                          href={`${API}/api/image/${item.id}`}
                          target="_blank"
                          rel="noreferrer"
                        >
                          View
                        </a>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="historyFoot">
            Showing {filteredHistory.length} of {history.length}
            {" "}retrieved records.
          </div>
        </section>

        <footer>
          <b>OCEANVISION AI / V3</b>
          <span>Marine computer vision — Research portfolio</span>
        </footer>
      </section>
    </main>
  );
}

function Metric({
  label,
  value,
  note
}: {
  label: string;
  value: string | number;
  note: string;
}) {
  return (
    <div className="metric">
      <div className="metricTop">{label}</div>
      <strong>{value}</strong>
      <small>{note}</small>
    </div>
  );
}

function ResultCard({ result }: { result: Result }) {
  const detections = [...result.detections].sort(
    (a, b) => b.confidence - a.confidence
  );

  return (
    <div className="modelResult">
      <div className="imageHeading">
        <b>{result.model_name || result.model}</b>
        <span>{result.device}</span>
      </div>

      <div className="outputImage">
        <img
          src={`${API}${result.annotated_image_url}`}
          alt={`${result.model_name} segmentation output`}
        />
      </div>

      <div className="modelResultMetrics">
        <Metric
          label="DETECTIONS"
          value={result.total_detections}
          note="Predicted instances"
        />
        <Metric
          label="MEAN CONFIDENCE"
          value={
            result.total_detections
              ? formatNumber(result.mean_confidence, 2, 100, "%")
              : "—"
          }
          note="Not accuracy"
        />
        <Metric
          label="INFERENCE"
          value={formatNumber(result.inference_ms, 2, 1, " ms")}
          note="Model-reported latency"
        />
        <Metric
          label="PROCESSING"
          value={formatNumber(result.processing_ms, 2, 0.001, " s")}
          note="Backend processing"
        />
      </div>

      <div className="modelDetails">
        <span>Model loading</span>
        <b>{formatNumber(result.model_load_ms, 2, 1, " ms")}</b>

        <span>Prediction duration</span>
        <b>{formatNumber(result.prediction_ms, 2, 1, " ms")}</b>

        <span>Threshold</span>
        <b>{formatNumber(result.confidence_threshold, 0, 100, "%")}</b>
      </div>

      <div className="detectionHeader sectionGap">
        <h3>Detected instances</h3>
        <a
          href={`${API}${result.annotated_image_url}`}
          target="_blank"
          rel="noreferrer"
        >
          Full image
        </a>
      </div>

      {detections.length === 0 ? (
        <div className="empty">No fish detected.</div>
      ) : (
        <div className="tableWrap">
          <table>
            <thead>
              <tr>
                <th>Instance</th>
                <th>Class</th>
                <th>Confidence</th>
                <th>Mask</th>
              </tr>
            </thead>
            <tbody>
              {detections.map((item, i) => (
                <tr key={i}>
                  <td>#{i + 1}</td>
                  <td>{item.label}</td>
                  <td>{formatNumber(item.confidence, 1, 100, "%")}</td>
                  <td>{item.polygon?.length ? "Available" : "None"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

type Field = [string, string, number, string];

function BenchmarkTable({
  rows,
  fields
}: {
  rows?: BenchmarkRow[] | null;
  fields: Field[];
}) {
  const nano = rows?.find(r => r.model === "YOLO26n-seg");
  const medium = rows?.find(r => r.model === "YOLO26m-seg");

  if (!nano || !medium) {
    return <div className="empty">Benchmark data unavailable.</div>;
  }

  return (
    <div className="tableWrap">
      <table className="benchmarkTable">
        <thead>
          <tr>
            <th>Metric</th>
            <th>YOLO26n-seg</th>
            <th>YOLO26m-seg</th>
          </tr>
        </thead>
        <tbody>
          {fields.map(([key, label, multiplier, suffix]) => (
            <tr key={key}>
              <td>{label}</td>
              <td>{formatNumber(nano[key], 2, multiplier, suffix)}</td>
              <td>{formatNumber(medium[key], 2, multiplier, suffix)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function BenchmarkChart({
  title,
  rows,
  field,
  multiplier = 1,
  suffix = "",
  maximum
}: {
  title: string;
  rows?: BenchmarkRow[] | null;
  field: string;
  multiplier?: number;
  suffix?: string;
  maximum?: number;
}) {
  const data = (rows || [])
    .filter(r =>
      r.model === "YOLO26n-seg" ||
      r.model === "YOLO26m-seg"
    )
    .filter(r =>
      r[field] !== null &&
      r[field] !== undefined &&
      r[field] !== "" &&
      Number.isFinite(Number(r[field]))
    )
    .map(r => ({
      name: String(r.model),
      value: Number(r[field]) * multiplier
    }));

  const max = maximum ??
    Math.max(1, ...data.map(r => r.value));

  return (
    <div className="benchmarkCard">
      <h4>{title}</h4>

      {data.length === 0 && (
        <p className="evaluationNote">No data available.</p>
      )}

      {data.map(item => (
        <div className="performance" key={item.name}>
          <div className="performanceHeader">
            <span>{item.name}</span>
            <b>{item.value.toFixed(2)}{suffix}</b>
          </div>

          <div className="performanceTrack">
            <div
              className={
                item.name === "YOLO26n-seg"
                  ? "nanoBar"
                  : "mediumBar"
              }
              style={{
                width: `${Math.min(100, Math.max(0, item.value / max * 100))}%`
              }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}
