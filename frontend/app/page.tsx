
"use client";

import { useEffect, useState } from "react";

const API =
  process.env.NEXT_PUBLIC_API_BASE_URL ||
  "http://localhost:8000";

type Analysis = {
  id: number;
  filename: string;
  created_at: string;
  mode: string;
  total_detections: number;
  species_counts: Record<string, number>;
};

type Detection = {
  label: string;
  confidence: number;
  bbox: number[];
  polygon?: number[][];
};

type Result = Analysis & {
  model: string;
  device: string;
  confidence_threshold: number;
  inference_ms: number;
  processing_ms: number;
  detections: Detection[];
  annotated_image_url: string;
};

type ModelStatus = {
  mode: string;
  model_configured: boolean;
  model_loaded: boolean;
  model_name: string;
  device: string;
  gpu: string | null;
};

type Summary = {
  analyses: number;
  detections: number;
  model: ModelStatus;
  modes: Record<string, number>;
};

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState<Result | null>(null);
  const [history, setHistory] = useState<Analysis[]>([]);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [confidence, setConfidence] = useState(0.35);
  const [busy, setBusy] = useState(false);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);

  async function refresh() {
    try {
      const [h, s] = await Promise.all([
        fetch(`${API}/api/history`, { cache: "no-store" }),
        fetch(`${API}/api/summary`, { cache: "no-store" })
      ]);

      if (!h.ok || !s.ok) {
        throw new Error("Backend request failed.");
      }

      setHistory(await h.json());
      setSummary(await s.json());
      setConnected(true);
    } catch {
      setConnected(false);
      setError(
        "Backend not reachable. Start FastAPI on port 8000."
      );
    }
  }

  useEffect(() => {
    refresh();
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

    if (
      !["image/jpeg", "image/png", "image/webp"].includes(
        f.type
      )
    ) {
      setError("Please select a JPG, PNG or WEBP image.");
      return;
    }

    if (f.size > 15 * 1024 * 1024) {
      setError("Maximum file size is 15 MB.");
      return;
    }

    setFile(f);
    setResult(null);
    setError("");
  }

  async function analyze() {
    if (!file || busy) return;

    setBusy(true);
    setError("");
    setResult(null);

    const data = new FormData();
    data.append("file", file);
    data.append("confidence", confidence.toString());

    try {
      const response = await fetch(`${API}/api/analyze`, {
        method: "POST",
        body: data
      });

      const payload = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof payload.detail === "string"
            ? payload.detail
            : "Image analysis failed."
        );
      }

      setResult(payload);
      await refresh();
    } catch (e: unknown) {
      setError(
        e instanceof Error
          ? e.message
          : "Could not analyze image."
      );
    } finally {
      setBusy(false);
    }
  }

  function reset() {
    setFile(null);
    setResult(null);
    setError("");
  }

  const model = summary?.model;

  const gpuEnabled =
    model?.device?.startsWith("cuda") ?? false;

  const modelReady =
    connected && model?.model_loaded === true;

  const averageConfidence =
    result && result.detections.length > 0
      ? result.detections.reduce(
          (sum, item) => sum + item.confidence,
          0
        ) / result.detections.length
      : null;

  const sortedDetections = result
    ? [...result.detections].sort(
        (a, b) => b.confidence - a.confidence
      )
    : [];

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

        <a className="nav active" href="#overview">
          <span>Overview</span>
        </a>

        <a className="nav" href="#analysis">
          <span>Image analysis</span>
        </a>

        <a className="nav" href="#history">
          <span>Observation history</span>
        </a>

        <a className="nav" href={`${API}/api/export.csv`}>
          <span>Export reports</span>
        </a>

        <div className="sidebarModel">
          <small>ACTIVE MODEL</small>
          <b>OceanVision V2</b>
          <span>YOLO26n-seg</span>
          <span>Single-class fish segmentation</span>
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
              MARINE BIODIVERSITY / WORKSPACE
            </div>
            <h1>Monitoring overview</h1>
          </div>

          <div className={`status ${modelReady ? "live" : "offline"}`}>
            <i />
            {modelReady
              ? "Model online"
              : connected
              ? "Model unavailable"
              : "Backend offline"}
          </div>
        </header>

        <div className="intro">
          <div>
            <div className="eyebrow">OCEANVISION AI / V2</div>
            <h2>Observe below the surface.</h2>
            <p>
              AI-powered fish detection and instance segmentation
              for underwater imagery.
            </p>
          </div>

          <div className="versionTag">
            INSTANCE SEGMENTATION
          </div>
        </div>

        <div className="metrics">

          <Metric
            label="TOTAL ANALYSES"
            value={summary?.analyses ?? "--"}
            note="Recorded image analyses"
          />

          <Metric
            label="TOTAL DETECTIONS"
            value={summary?.detections ?? "--"}
            note="Includes historical demo records"
          />

          <Metric
            label="COMPUTE DEVICE"
            value={
              !connected
                ? "--"
                : gpuEnabled
                ? "GPU"
                : "CPU"
            }
            note={model?.gpu || model?.device || "Not connected"}
          />

          <Metric
            label="MODEL STATUS"
            value={modelReady ? "Ready" : "Offline"}
            note="OceanVision V2 segmentation"
          />

        </div>

        <section className="panel analysisPanel" id="analysis">

          <div className="panelHead">
            <div>
              <span className="eyebrow">COMPUTER VISION</span>
              <h3>New image analysis</h3>
            </div>
            <span className="step">01 / ANALYZE</span>
          </div>

          <div className="settings">

            <div className="confidenceControl">
              <div className="controlHeader">
                <label htmlFor="confidence">
                  Confidence threshold
                </label>
                <strong>
                  {Math.round(confidence * 100)}%
                </strong>
              </div>

              <input
                id="confidence"
                type="range"
                min="0.10"
                max="0.95"
                step="0.05"
                value={confidence}
                disabled={busy}
                onChange={e =>
                  setConfidence(Number(e.target.value))
                }
              />

              <div className="rangeLabels">
                <span>More detections</span>
                <span>Stricter filtering</span>
              </div>
            </div>

            <div className="modelInfo">
              <small>INFERENCE ENGINE</small>
              <b>YOLO26n-seg</b>
              <span>
                {gpuEnabled
                  ? "CUDA acceleration"
                  : modelReady
                  ? "CPU inference"
                  : "Awaiting backend"}
              </span>
            </div>

          </div>

          <div className="comparisonGrid">

            <div className="imageColumn">
              <div className="imageHeading">
                <b>Original image</b>
                <span>INPUT</span>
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
                  accept="image/png,image/jpeg,image/webp"
                  disabled={busy}
                  onChange={e => {
                    chooseFile(e.target.files?.[0]);
                    e.target.value = "";
                  }}
                />
              </label>
            </div>

            <div className="imageColumn">
              <div className="imageHeading">
                <b>Segmentation result</b>
                <span>OUTPUT</span>
              </div>

              <div className="outputImage">
                {busy ? (
                  <div className="dropInner">
                    <div className="spinner" />
                    <b>Analyzing image...</b>
                    <span>Running fish segmentation</span>
                  </div>
                ) : result ? (
                  <img
                    src={`${API}${result.annotated_image_url}`}
                    alt="Fish segmentation output"
                  />
                ) : (
                  <div className="dropInner">
                    <div className="outputIcon">AI</div>
                    <b>Awaiting analysis</b>
                    <span>Segmentation results will appear here</span>
                  </div>
                )}
              </div>
            </div>

          </div>

          <div className="uploadActions">
            <span>
              {file ? file.name : "No image selected"}
            </span>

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
                onClick={analyze}
                disabled={!file || busy || !modelReady}
              >
                {busy ? "Analyzing..." : "Run segmentation"}
              </button>
            </div>
          </div>

          {error && (
            <div className="error" role="alert">
              {error}
              {!connected && (
                <button onClick={refresh}>Retry connection</button>
              )}
            </div>
          )}

          {result && (
            <div className="resultBlock">

              <div className="panelHead">
                <div>
                  <span className="eyebrow">INFERENCE REPORT</span>
                  <h3>Analysis complete</h3>
                </div>
                <span className="resultTag">
                  {result.mode === "yolo"
                    ? "REAL AI PREDICTION"
                    : "DEMO DATA"}
                </span>
              </div>

              <div className="resultMetrics">

                <Metric
                  label="DETECTED FISH"
                  value={result.total_detections}
                  note="Predicted instances"
                />

                <Metric
                  label="MEAN CONFIDENCE"
                  value={
                    averageConfidence !== null
                      ? `${(averageConfidence * 100).toFixed(1)}%`
                      : "--"
                  }
                  note="Not an accuracy measure"
                />

                <Metric
                  label="INFERENCE TIME"
                  value={`${result.inference_ms.toFixed(1)} ms`}
                  note="Reported model inference"
                />

                <Metric
                  label="PROCESSING TIME"
                  value={`${(result.processing_ms / 1000).toFixed(2)} s`}
                  note="Backend image processing"
                />

              </div>

              <div className="resultMeta">
                <span>Model: {result.model}</span>
                <span>Device: {result.device}</span>
                <span>
                  Threshold: {Math.round(result.confidence_threshold * 100)}%
                </span>
              </div>

              <div className="detectionHeader">
                <h3>Detected instances</h3>

                <a
                  href={`${API}${result.annotated_image_url}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  Open full image
                </a>
              </div>

              {sortedDetections.length === 0 ? (
                <div className="empty">
                  No fish detected at the selected threshold.
                </div>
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
                      {sortedDetections.map((item, index) => (
                        <tr key={index}>
                          <td>
                            #{String(index + 1).padStart(2, "0")}
                          </td>
                          <td>{item.label}</td>
                          <td>
                            <div className="confidenceCell">
                              <div className="confidenceTrack">
                                <div
                                  className="confidenceFill"
                                  style={{
                                    width: `${item.confidence * 100}%`
                                  }}
                                />
                              </div>
                              <span>
                                {(item.confidence * 100).toFixed(1)}%
                              </span>
                            </div>
                          </td>
                          <td>
                            {item.polygon && item.polygon.length > 0
                              ? "Available"
                              : "None"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <p className="notice">
                Predictions may contain missed fish or false positives.
                Detected instances are not a verified population count.
                This model does not identify individual fish species.
              </p>

            </div>
          )}

        </section>

        <div className="bottomGrid">

          <section className="panel" id="history">

            <div className="panelHead">
              <div>
                <span className="eyebrow">OBSERVATION LOG</span>
                <h3>Recent analyses</h3>
              </div>

              <a href={`${API}/api/export.csv`}>
                Export CSV
              </a>
            </div>

            {history.length === 0 ? (
              <div className="empty">
                No observations available.
              </div>
            ) : (
              <div className="historyList">
                {history.slice(0, 7).map(item => (
                  <div className="historyItem" key={item.id}>

                    <div className="historyIcon">
                      {item.mode === "demo" ? "D" : "AI"}
                    </div>

                    <div className="historyInfo">
                      <b>{item.filename}</b>
                      <small>
                        {new Date(item.created_at).toLocaleString()}
                      </small>
                    </div>

                    <div className="historyCount">
                      <b>{item.total_detections}</b>
                      <small>
                        {item.mode === "demo" ? "DEMO" : "YOLO"}
                      </small>
                    </div>

                    <a
                      className="historyLink"
                      href={`${API}/api/image/${item.id}`}
                      target="_blank"
                      rel="noreferrer"
                    >
                      View
                    </a>

                  </div>
                ))}
              </div>
            )}

            <div className="historyFoot">
              Showing {Math.min(history.length, 7)} recent analyses
            </div>

          </section>

          <section className="panel">

            <div className="panelHead">
              <div>
                <span className="eyebrow">MODEL EVALUATION</span>
                <h3>OceanVision V2 performance</h3>
              </div>
            </div>

            <p className="evaluationNote">
              Held-out dataset test split: 118 images.
              These metrics are not live prediction accuracy.
            </p>

            <Performance label="Mask precision" value={92.03} />
            <Performance label="Box precision" value={79.74} />
            <Performance label="Box mAP@50" value={67.26} />
            <Performance label="Mask mAP@50" value={63.65} />
            <Performance label="Box recall" value={60.88} />
            <Performance label="Mask recall" value={54.62} />

            <div className="modelDetails">
              <span>Architecture</span><b>YOLO26n-seg</b>
              <span>Parameters</span><b>2.7 million</b>
              <span>Training resolution</span><b>640 px</b>
              <span>Dataset images</span><b>1,156</b>
              <span>Target classes</span><b>1 (fish)</b>
            </div>

          </section>

        </div>

        <footer>
          <b>OCEANVISION AI / V2</b>
          <span>Marine computer vision - Research portfolio prototype</span>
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

function Performance({
  label,
  value
}: {
  label: string;
  value: number;
}) {
  return (
    <div className="performance">
      <div className="performanceHeader">
        <span>{label}</span>
        <b>{value.toFixed(2)}%</b>
      </div>
      <div className="performanceTrack">
        <div style={{ width: `${value}%` }} />
      </div>
    </div>
  );
}
