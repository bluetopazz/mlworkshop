"use client";

import { AnimatePresence, motion } from "framer-motion";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { useDeferredValue, useEffect, useMemo, useState } from "react";

import type { PhysicsArchitecture, PhysicsComparison, PhysicsLaunchPreview, PhysicsModelStateBundle, PhysicsRunDetail, PhysicsRunManifest } from "@/lib/physicsAi";
import type { ResearchStream } from "@/lib/researchStreams";
import { NeuralArchitectureCinema } from "@/components/NeuralArchitectureCinema";
import { formatDate, formatNumber, PanelHeader } from "@/components/SuitePanels";
import { ActionButton, StatusBadge } from "@/components/WorkbenchPrimitives";

type ExperimentSummary = {
  id: string;
  name: string;
  domain: string;
  type: string;
  launchModes: string[];
  templateIds: string[];
  frontendPage: string;
  relatedNotebook: string | null;
  artifacts: string[];
  workerAction?: string | null;
  notes?: string | null;
  datasetId: string;
  family: string;
  experimentMode: string;
  resourceProfile: {
    gpu_count: number;
    cpus: number;
    memory_gb: number;
    time_limit: string;
    environment: string;
  };
  resourcePresets: Record<string, { gpu_count: number; cpus: number; memory_gb: number; time_limit: string; environment: string }>;
  supportsComparisonReady: boolean;
  supportsVolumeView: boolean;
  supportsRolloutCurves: boolean;
  metricFamily: string;
  artifactContractVersion: string;
};

type DatasetSummary = {
  dataset_id: string;
  best_model: string;
  failure_mode: string;
  confidence: string;
  last_run_at: string | null;
  attention_items: Array<{ severity: string; message: string }>;
  relative_gain_vs_classical?: number | null;
};

type WorkbenchSummary = {
  generatedAt: string;
  runtime: Record<string, unknown> & {
    counts_by_status?: Record<string, number>;
    current_experiment?: {
      dataset: string | null;
      model_family: string | null;
      stage: string | null;
      eta: string | null;
    };
  };
  experiments: ExperimentSummary[];
  runs: PhysicsRunManifest[];
  latestByDataset: Record<string, PhysicsRunManifest>;
  comparisons: PhysicsComparison[];
  datasetSummaries: Record<string, DatasetSummary>;
  attentionItems: Array<{ severity: string; message: string }>;
};

type RoomKey = "overview" | "experiments" | "comparison" | "visualization" | "architecture" | "reports";
type ArchitectureSectionKey = "overview" | "operator_flow" | "activations" | "latent_geometry" | "correction_dynamics" | "physics_constraints" | "failure_modes" | "rollout_dynamics" | "topology" | "comparison";
type ResourcesState = {
  gpu_count: number;
  cpus: number;
  memory_gb: number;
  time_limit: string;
  priority_preset: string;
  environment: string;
};

const ROOMS: Array<{ id: RoomKey; label: string }> = [
  { id: "overview", label: "Overview" },
  { id: "experiments", label: "Experiments" },
  { id: "comparison", label: "Comparison" },
  { id: "visualization", label: "Visualization" },
  { id: "architecture", label: "Architecture" },
  { id: "reports", label: "Reports" },
];

const FIELD_PREFERENCE: Record<string, string[]> = {
  turbulence_gravity_cooling: ["density", "temperature", "velocity_magnitude", "vorticity"],
  MHD_64: ["density", "velocity_magnitude", "magnetic_magnitude", "divergence_proxy", "vorticity"],
};

const ARCHITECTURE_SECTIONS: Array<{ id: ArchitectureSectionKey; label: string }> = [
  { id: "overview", label: "Overview" },
  { id: "operator_flow", label: "Operator Flow" },
  { id: "activations", label: "Activations" },
  { id: "latent_geometry", label: "Latent Geometry" },
  { id: "correction_dynamics", label: "Correction Dynamics" },
  { id: "physics_constraints", label: "Physics Constraints" },
  { id: "failure_modes", label: "Failure Modes" },
  { id: "rollout_dynamics", label: "Rollout Dynamics" },
  { id: "topology", label: "Topology" },
  { id: "comparison", label: "Comparison" },
];

function scoreSeverityClass(severity: string) {
  if (severity === "warning") return "warningPanel";
  if (severity === "info") return "infoPanel";
  return "secondaryPanel";
}

function metricFamilyBadge(metricFamily: string) {
  return metricFamily === "published_vrmse" ? "Published Benchmark" : "Notebook Metric";
}

function confidenceBadge(confidence: string | undefined) {
  switch (confidence) {
    case "moderate":
      return "Confidence: moderate";
    case "limited":
      return "Confidence: limited";
    default:
      return "Confidence: guarded";
  }
}

function formatElapsed(value: string | null | undefined) {
  if (!value) return "Unavailable";
  return formatDate(value);
}

function ColorHeatmap({
  grid,
  map = "viridis",
  label,
}: {
  grid: number[][];
  map?: "viridis" | "magma" | "plasma" | "coolwarm";
  label: string;
}) {
  const size = 220;
  const rows = grid.length;
  const cols = grid[0]?.length ?? 0;
  const flat = grid.flat();
  const min = Math.min(...flat);
  const max = Math.max(...flat);
  return (
    <svg viewBox={`0 0 ${size} ${size}`} className="physicsHeatmap" role="img" aria-label={label}>
      {grid.map((row, y) =>
        row.map((value, x) => {
          const normalized = (value - min) / Math.max(max - min, 1e-6);
          return (
            <rect
              key={`${x}-${y}`}
              x={(x / Math.max(cols, 1)) * size}
              y={(y / Math.max(rows, 1)) * size}
              width={size / Math.max(cols, 1)}
              height={size / Math.max(rows, 1)}
              fill={colorMap(map, normalized)}
            />
          );
        }),
      )}
    </svg>
  );
}

function vectorFieldFromPayload(payload: Record<string, unknown> | null) {
  const vectorField = payload?.vector_field;
  return vectorField && typeof vectorField === "object" ? vectorField as Record<string, unknown> : null;
}

function FlowFieldScene({
  payload,
  title,
}: {
  payload: Record<string, unknown> | null;
  title: string;
}) {
  const vector = vectorFieldFromPayload(payload);
  const arrows = Array.isArray(vector?.arrows) ? vector.arrows as Array<Record<string, unknown>> : [];
  const streamlines = Array.isArray(vector?.streamlines) ? vector.streamlines as Array<Array<[number, number]>> : [];
  const magnitudeGrid = Array.isArray(vector?.magnitude_grid) ? vector.magnitude_grid as number[][] : [];
  if (!vector || arrows.length === 0 || magnitudeGrid.length === 0) {
    return <UnavailablePanel title={title} note="No in-plane vector field was exported for this selection." />;
  }
  const size = 220;
  const rows = magnitudeGrid.length;
  const cols = magnitudeGrid[0]?.length ?? 0;
  const flat = magnitudeGrid.flat();
  const min = Math.min(...flat);
  const max = Math.max(...flat);
  return (
    <div className="flowFieldScene">
      <svg viewBox={`0 0 ${size} ${size}`} className="physicsHeatmap flowFieldBackdrop" role="img" aria-label={title}>
        {magnitudeGrid.map((row, y) =>
          row.map((value, x) => {
            const normalized = (value - min) / Math.max(max - min, 1e-6);
            return (
              <rect
                key={`bg-${x}-${y}`}
                x={(x / Math.max(cols, 1)) * size}
                y={(y / Math.max(rows, 1)) * size}
                width={size / Math.max(cols, 1)}
                height={size / Math.max(rows, 1)}
                fill={colorMap("viridis", normalized)}
                opacity={0.42}
              />
            );
          }),
        )}
        {streamlines.map((line, index) => (
          <path
            key={`line-${index}`}
            className="flowStreamline"
            d={`M ${line.map(([x, y]) => `${x * size} ${y * size}`).join(" L ")}`}
          />
        ))}
        {arrows.map((arrow, index) => {
          const x = Number(arrow.x ?? 0) * size;
          const y = Number(arrow.y ?? 0) * size;
          const u = Number(arrow.u ?? 0);
          const v = Number(arrow.v ?? 0);
          const magnitude = Math.hypot(u, v) || 1;
          const scale = 8 + Number(arrow.normalized ?? 0) * 12;
          const dx = (u / magnitude) * scale;
          const dy = (v / magnitude) * scale;
          return (
            <g key={`arrow-${index}`} className="flowArrow">
              <line x1={x} y1={y} x2={x + dx} y2={y + dy} />
              <circle cx={x} cy={y} r={1.4 + Number(arrow.normalized ?? 0) * 1.8} />
            </g>
          );
        })}
      </svg>
      <div className="flowFieldLegend">
        <span>{String(vector.basis ?? "flow").replaceAll("_", " ")} field</span>
        <span>{String(vector.plane ?? "xy").toUpperCase()} @ depth {String(vector.depth ?? 0)}</span>
      </div>
    </div>
  );
}

function colorMap(name: "viridis" | "magma" | "plasma" | "coolwarm", t: number) {
  const stops: Record<typeof name, Array<[number, number, number]>> = {
    viridis: [
      [68, 1, 84],
      [59, 82, 139],
      [33, 145, 140],
      [94, 201, 98],
      [253, 231, 37],
    ],
    magma: [
      [0, 0, 4],
      [72, 18, 122],
      [187, 55, 84],
      [249, 142, 8],
      [252, 253, 191],
    ],
    plasma: [
      [13, 8, 135],
      [126, 3, 167],
      [203, 71, 119],
      [248, 149, 64],
      [240, 249, 33],
    ],
    coolwarm: [
      [59, 76, 192],
      [141, 176, 254],
      [221, 221, 221],
      [244, 153, 122],
      [180, 4, 38],
    ],
  };
  const palette = stops[name];
  const scaled = Math.min(Math.max(t, 0), 1) * (palette.length - 1);
  const left = Math.floor(scaled);
  const right = Math.min(palette.length - 1, left + 1);
  const frac = scaled - left;
  const rgb = palette[left].map((value, index) => Math.round(value + (palette[right][index] - value) * frac));
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

function UnavailablePanel({ title, note }: { title: string; note: string }) {
  return (
    <div className="physicsUnavailable">
      <p className="micro">{title}</p>
      <p className="mutedLine">{note}</p>
    </div>
  );
}

function MetricPanel({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <article className="metricPanel">
      <span>{label}</span>
      <strong>{value}</strong>
      {note ? <small>{note}</small> : null}
    </article>
  );
}

function RolloutChart({
  notebookSeries,
  anchors,
}: {
  notebookSeries: Record<string, unknown>[];
  anchors: Record<string, unknown>[];
}) {
  const width = 720;
  const height = 220;
  const pad = 28;
  const anchorPoints = anchors.flatMap((entry) => {
    const refAnchors = Array.isArray(entry.reference_anchors) ? entry.reference_anchors as Array<Record<string, unknown>> : [];
    return refAnchors.map((item) => ({
      step: typeof item.step === "number" ? item.step : 0,
      value: typeof item.value === "number" ? item.value : 0,
      label: String(item.label ?? "reference"),
      series: String(item.series ?? "reference"),
    }));
  });
  const hasNotebook = notebookSeries.some((entry) => entry.available === true);
  if (!hasNotebook && anchorPoints.length === 0) {
    return <div className="emptyChart">No rollout trajectory artifacts are available for this comparison yet.</div>;
  }
  const allValues = anchorPoints.map((point) => point.value);
  const maxY = Math.max(...allValues, 1);
  const maxX = Math.max(...anchorPoints.map((point) => point.step), 30);
  return (
    <svg className="physicsChart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Rollout degradation chart">
      <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} />
      <line x1={pad} y1={pad} x2={pad} y2={height - pad} />
      {anchorPoints.map((point, index) => {
        const x = pad + (point.step / Math.max(maxX, 1)) * (width - pad * 2);
        const y = height - pad - (point.value / Math.max(maxY, 1e-6)) * (height - pad * 2);
        return (
          <g key={`${point.series}-${index}`}>
            <circle cx={x} cy={y} r={5} fill="var(--signal)" />
            <text x={x + 6} y={y - 6}>{point.series}</text>
          </g>
        );
      })}
      <text x={pad} y={height - 6}>t = 0</text>
      <text x={width - pad - 48} y={height - 6}>t = {maxX}</text>
      <text x={pad + 4} y={pad + 12}>{formatNumber(maxY)}</text>
      <text x={pad + 4} y={height - pad - 6}>0</text>
    </svg>
  );
}

function readGrid(payload: Record<string, unknown> | null, key: string) {
  const value = payload?.[key];
  return Array.isArray(value) ? value as number[][] : null;
}

function observatoryGrid(payload: Record<string, unknown> | null) {
  const value = payload?.grid;
  return Array.isArray(value) ? value as number[][] : null;
}

function formatVerdictLine(value: unknown, fallback: string) {
  return typeof value === "string" && value.trim().length > 0 ? value : fallback;
}

function ArchitecturePanel({ architecture }: { architecture: PhysicsArchitecture }) {
  const variants = Array.isArray(architecture.variants) ? architecture.variants : null;
  const blocks = Array.isArray(architecture.blocks) ? architecture.blocks : [];
  return (
    <article className={architecture.reference_only ? "secondaryPanel" : "primaryPanel"}>
      <p className="micro">{architecture.reference_only ? "REFERENCE ARCHITECTURE" : "CHECKPOINT ARCHITECTURE"}</p>
      <h3>{architecture.title}</h3>
      <p className="mutedLine">{architecture.dataset ?? "multi-dataset"} · {architecture.parameter_count ? `${architecture.parameter_count.toLocaleString()} params` : "parameter count unavailable"}</p>
      {variants ? (
        <div className="architectureVariantList">
          {variants.map((variant, index) => (
            <div key={`${architecture.model_id}-${index}`} className="architectureVariant">
              <strong>{String(variant.dataset ?? variant.model_name ?? `Variant ${index + 1}`)}</strong>
              <p className="mutedLine">{String(variant.model_name ?? "architecture variant")}</p>
              <p className="mutedLine">{typeof variant.parameter_count === "number" ? `${Number(variant.parameter_count).toLocaleString()} params` : "parameter count unavailable"}</p>
            </div>
          ))}
        </div>
      ) : null}
      <div className="architectureBlockGrid">
        {blocks.map((block, index) => (
          <button key={`${architecture.model_id}-${index}`} type="button" className="architectureBlock" title={String(block.role ?? "")}>
            <span>{String(block.label ?? block.id ?? `Block ${index + 1}`)}</span>
            <strong>{String(block.role ?? "model block")}</strong>
            {"tensor_shape" in block && Array.isArray(block.tensor_shape) ? <small>{(block.tensor_shape as string[]).join(" x ")}</small> : null}
          </button>
        ))}
      </div>
      {Array.isArray(architecture.physics_loss_connections) && architecture.physics_loss_connections.length > 0 ? (
        <div className="comparisonMetricList">
          {architecture.physics_loss_connections.map((item) => <small key={item}>{item}</small>)}
        </div>
      ) : null}
      {Array.isArray(architecture.notes) ? architecture.notes.map((note) => <p key={note} className="mutedLine">{note}</p>) : null}
    </article>
  );
}

function ArchitectureInlineMetric({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <article className="architectureMetric">
      <span>{label}</span>
      <strong>{value}</strong>
      {note ? <small>{note}</small> : null}
    </article>
  );
}

function ArchitectureUnavailable({ title, note }: { title: string; note: string }) {
  return (
    <article className="secondaryPanel architectureUnavailablePanel">
      <p className="micro">{title}</p>
      <p className="mutedLine">{note}</p>
    </article>
  );
}

function ArchitectureFlow({ items }: { items: Array<Record<string, unknown>> }) {
  return (
    <div className="architectureFlow animatedArchitectureFlow">
      {items.map((item, index) => (
        <motion.div
          key={`${String(item.stage ?? item.label ?? index)}`}
          className="architectureFlowStep"
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.22, delay: index * 0.05, ease: "easeOut" }}
        >
          <span>{String(index + 1).padStart(2, "0")}</span>
          <strong>{String(item.stage ?? item.label ?? `Stage ${index + 1}`)}</strong>
          <p>{String(item.role ?? "operator stage")}</p>
          <motion.div
            className="architectureSignal"
            animate={{ backgroundPositionX: ["0%", "100%"] }}
            transition={{ duration: 2.8, repeat: Infinity, ease: "linear" }}
          />
        </motion.div>
      ))}
    </div>
  );
}

function architectureGraphPath(architecture: PhysicsArchitecture | null, datasetId: string) {
  if (!architecture) return null;
  if (typeof architecture.graph_path === "string") return architecture.graph_path;
  const variant = Array.isArray(architecture.variants)
    ? architecture.variants.find((item) => item?.dataset === datasetId && typeof item.graph_path === "string")
    : null;
  if (variant && typeof variant.graph_path === "string") return variant.graph_path;
  return null;
}

function architectureTruthPath(architecture: PhysicsArchitecture | null, datasetId: string) {
  if (!architecture) return null;
  if (typeof architecture.architecture_truth_path === "string") return architecture.architecture_truth_path;
  const variant = Array.isArray(architecture.variants)
    ? architecture.variants.find((item) => item?.dataset === datasetId && typeof item.architecture_truth_path === "string")
    : null;
  if (variant && typeof variant.architecture_truth_path === "string") return variant.architecture_truth_path;
  return null;
}

function graphNodeColor(type: string) {
  switch (type) {
    case "constraint":
      return "rgba(127,214,164,0.9)";
    case "projection":
      return "rgba(248,149,64,0.92)";
    case "correction_head":
      return "rgba(255,90,31,0.94)";
    case "latent":
      return "rgba(203,71,119,0.92)";
    case "residual":
      return "rgba(141,176,254,0.9)";
    case "decoder":
      return "rgba(240,249,33,0.88)";
    default:
      return "rgba(245,239,225,0.82)";
  }
}

function ArchitectureGraphView({
  payload,
  mode,
}: {
  payload: Record<string, unknown> | null;
  mode: "flow" | "topology";
}) {
  const nodes = Array.isArray(payload?.nodes) ? payload.nodes as Array<Record<string, unknown>> : [];
  const edges = Array.isArray(payload?.edges) ? payload.edges as Array<Record<string, unknown>> : [];
  const [activeIndex, setActiveIndex] = useState(0);

  useEffect(() => {
    if (mode !== "flow" || nodes.length === 0) return;
    const timer = window.setInterval(() => {
      setActiveIndex((current) => (current + 1) % nodes.length);
    }, 1400);
    return () => window.clearInterval(timer);
  }, [mode, nodes.length]);

  if (nodes.length === 0) {
    return <UnavailablePanel title="Operator graph" note="No operator graph export is linked to this model/dataset pair." />;
  }

  const width = 1080;
  const height = 420;
  const paddingX = 110;
  const paddingY = 90;
  const xs = nodes.map((node) => Number((node.position as Record<string, unknown> | undefined)?.x ?? 0));
  const ys = nodes.map((node) => Number((node.position as Record<string, unknown> | undefined)?.y ?? 0));
  const minX = Math.min(...xs, 0);
  const maxX = Math.max(...xs, 1);
  const minY = Math.min(...ys, -120);
  const maxY = Math.max(...ys, 120);
  const projectX = (value: number) => paddingX + ((value - minX) / Math.max(maxX - minX, 1)) * (width - paddingX * 2);
  const projectY = (value: number) => paddingY + ((value - minY) / Math.max(maxY - minY, 1)) * (height - paddingY * 2);
  const nodeMap = Object.fromEntries(nodes.map((node, index) => {
    const position = (node.position as Record<string, unknown> | undefined) ?? {};
    return [String(node.id ?? index), {
      ...node,
      index,
      x: projectX(Number(position.x ?? index * 200)),
      y: projectY(Number(position.y ?? 0)),
    }];
  })) as Record<string, Record<string, unknown> & { index: number; x: number; y: number }>;

  return (
    <div className={`architectureGraphPanel ${mode === "flow" ? "architectureGraphFlow" : "architectureGraphTopology"}`}>
      <svg viewBox={`0 0 ${width} ${height}`} className="architectureGraphSvg" role="img" aria-label="Physics operator graph">
        <defs>
          <linearGradient id="tensor-edge-gradient" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="rgba(245,239,225,0.10)" />
            <stop offset="50%" stopColor="rgba(255,184,77,0.92)" />
            <stop offset="100%" stopColor="rgba(255,90,31,0.12)" />
          </linearGradient>
        </defs>
        {edges.map((edge, index) => {
          const source = nodeMap[String(edge.source ?? "")];
          const target = nodeMap[String(edge.target ?? "")];
          if (!source || !target) return null;
          const edgeType = String(edge.edge_type ?? "tensor_flow");
          const active = mode === "flow" && (source.index === activeIndex || target.index === activeIndex);
          return (
            <g key={`${String(edge.source ?? index)}-${String(edge.target ?? index)}-${edgeType}`}>
              <line
                x1={source.x}
                y1={source.y}
                x2={target.x}
                y2={target.y}
                className={`architectureEdge architectureEdge-${edgeType}`}
                stroke={edgeType === "physics_constraint" ? "rgba(127,214,164,0.82)" : edgeType === "correction" ? "rgba(255,90,31,0.88)" : "url(#tensor-edge-gradient)"}
                strokeDasharray={edgeType === "skip_connection" ? "6 8" : edgeType === "physics_constraint" ? "3 6" : "0"}
                strokeWidth={active ? 4 : 2.4}
              />
              {mode === "flow" ? (
                <motion.circle
                  r={5}
                  fill={edgeType === "physics_constraint" ? "rgba(127,214,164,1)" : "rgba(255,184,77,1)"}
                  animate={{ cx: [source.x, target.x], cy: [source.y, target.y], opacity: active ? [0.2, 1, 0.2] : [0.1, 0.4, 0.1] }}
                  transition={{ duration: active ? 1.2 : 1.8, repeat: Infinity, ease: "linear" }}
                />
              ) : null}
            </g>
          );
        })}
        {Object.values(nodeMap).map((node) => {
          const isActive = mode === "flow" && node.index === activeIndex;
          const shape = Array.isArray(node.tensor_shape) ? (node.tensor_shape as Array<number | string>).join(" × ") : "";
          const metadata = (node.metadata as Record<string, unknown> | undefined) ?? {};
          return (
            <g key={String(node.id)} transform={`translate(${node.x - 86}, ${node.y - 44})`}>
              <motion.rect
                width="172"
                height="88"
                rx="18"
                fill={isActive ? "rgba(255,90,31,0.18)" : "rgba(10,12,16,0.78)"}
                stroke={graphNodeColor(String(node.type ?? "field_branch"))}
                strokeWidth={isActive ? 2.6 : 1.4}
                animate={isActive ? { scale: [1, 1.02, 1] } : { scale: 1 }}
                transition={{ duration: 1.1, repeat: isActive ? Infinity : 0 }}
              />
              <text x="14" y="22" className="architectureNodeType">{String(node.type ?? "node").replaceAll("_", " ")}</text>
              <text x="14" y="42" className="architectureNodeLabel">{String(node.label ?? node.id ?? "node")}</text>
              <text x="14" y="60" className="architectureNodeRole">{String(node.role ?? "operator stage").slice(0, 44)}</text>
              <text x="14" y="76" className="architectureNodeShape">{shape || `params ${Number(node.params ?? 0).toLocaleString()}`}</text>
              {mode === "topology" && typeof metadata.topology_role === "string" ? (
                <text x="112" y="22" textAnchor="end" className="architectureNodeBadge">{String(metadata.topology_role).replaceAll("_", " ")}</text>
              ) : null}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function architectureDatasetPath(architecture: PhysicsArchitecture | null, datasetId: string) {
  if (!architecture) return null;
  if (architecture.state_bundle_paths?.[datasetId]) return architecture.state_bundle_paths[datasetId];
  if (architecture.state_bundle_path) return architecture.state_bundle_path;
  return null;
}

function observatoryManifestPathForRun(manifest: Pick<PhysicsRunManifest, "dataset_id" | "run_id">) {
  const slug = manifest.dataset_id === "MHD_64" ? "mhd" : "turbulence";
  return `artifacts/physics_ai/${slug}/${manifest.run_id}/research_observatory/manifest.json`;
}

function resolveArchitectureVariant(architecture: PhysicsArchitecture | null, datasetId: string): PhysicsArchitecture | null {
  if (!architecture) return null;
  if (!Array.isArray(architecture.variants)) return architecture;
  const matched = architecture.variants.find((variant) => variant.dataset === datasetId) ?? architecture.variants[0];
  if (!matched) return architecture;
  return {
    ...architecture,
    ...matched,
    dataset: String(matched.dataset ?? datasetId),
    state_bundle_path: architecture.state_bundle_paths?.[String(matched.dataset ?? datasetId)],
  };
}

function payloadAvailable(payload: Record<string, unknown> | null | undefined) {
  return payload?.available === true;
}

function ProjectionPlot({
  payload,
  title,
}: {
  payload: Record<string, unknown>;
  title: string;
}) {
  const points = Array.isArray(payload.points) ? payload.points as Array<Record<string, unknown>> : [];
  if (points.length === 0) {
    return <div className="emptyChart">No projection points were exported for this operator yet.</div>;
  }
  const width = 520;
  const height = 280;
  const pad = 32;
  const xValues = points.map((point) => Number(point.x ?? 0));
  const yValues = points.map((point) => Number(point.y ?? 0));
  const minX = Math.min(...xValues, 0);
  const maxX = Math.max(...xValues, 1);
  const minY = Math.min(...yValues, 0);
  const maxY = Math.max(...yValues, 1);
  const seriesClass = (series: unknown) =>
    series === "physics_nn" ? "var(--signal)" : series === "classical" ? "var(--accent-cool)" : series === "ground_truth" ? "var(--text-primary)" : "var(--muted)";
  return (
    <div className="projectionPanel">
      <svg className="physicsChart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={title}>
        <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} />
        <line x1={pad} y1={pad} x2={pad} y2={height - pad} />
        {points.map((point, index) => {
          const xValue = Number(point.x ?? 0);
          const yValue = Number(point.y ?? 0);
          const x = pad + ((xValue - minX) / Math.max(maxX - minX, 1e-6)) * (width - pad * 2);
          const y = height - pad - ((yValue - minY) / Math.max(maxY - minY, 1e-6)) * (height - pad * 2);
          return (
            <g key={`${String(point.label ?? point.series ?? index)}`}>
              <circle cx={x} cy={y} r={6} fill={seriesClass(point.series)} />
              <text x={x + 8} y={y - 8}>{String(point.label ?? point.series ?? `point ${index + 1}`)}</text>
            </g>
          );
        })}
      </svg>
      <p className="mutedLine">{String(payload.projection_method ?? "projection")}</p>
      {Array.isArray(payload.limitations) ? (
        <div className="comparisonMetricList">
          {(payload.limitations as string[]).map((item) => <small key={item}>{item}</small>)}
        </div>
      ) : null}
    </div>
  );
}

function ConstraintObservatory({ payload }: { payload: Record<string, unknown> }) {
  const rows = Array.isArray(payload.observables) ? payload.observables as Array<Record<string, unknown>> : [];
  if (rows.length === 0) {
    return <div className="emptyChart">No constraint-observatory values were exported for this operator yet.</div>;
  }
  return (
    <div className="physicsMetricRows">
      {rows.map((row) => {
        const classical = typeof row.classical === "number" ? row.classical as number : null;
        const physics = typeof row.physics_nn === "number" ? row.physics_nn as number : null;
        const max = Math.max(classical ?? 0, physics ?? 0, 1e-6);
        return (
          <div key={String(row.metric ?? "metric")} className="physicsMetricRow">
            <div className="physicsMetricRowHeader">
              <strong>{String(row.metric ?? "metric").replaceAll("_", " ")}</strong>
              <span>{String(row.direction ?? "operator observable").replaceAll("_", " ")}</span>
            </div>
            <div className="physicsMetricBars">
              <div className="physicsMetricBarGroup">
                <span>Classical</span>
                <div className="physicsMetricBarTrack"><div className="physicsMetricBar classicalBar" style={{ width: `${((classical ?? 0) / max) * 100}%` }} /></div>
                <small>{classical !== null ? formatNumber(classical, 3) : "n/a"}</small>
              </div>
              <div className="physicsMetricBarGroup">
                <span>Physics NN</span>
                <div className="physicsMetricBarTrack"><div className="physicsMetricBar hybridBar" style={{ width: `${((physics ?? 0) / max) * 100}%` }} /></div>
                <small>{physics !== null ? formatNumber(physics, 3) : "n/a"}</small>
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}

function ActivationAtlas({ payload }: { payload: Record<string, unknown> }) {
  const layers = Array.isArray(payload.layers) ? payload.layers as Array<Record<string, unknown>> : [];
  if (layers.length === 0) {
    return <div className="emptyChart">No activation layers were exported for this operator.</div>;
  }
  return (
    <div className="physicsCardGrid architectureGrid">
      {layers.slice(0, 6).map((layer) => {
        const slices = Array.isArray(layer.preview_slices) ? layer.preview_slices as number[][][] : [];
        return (
          <article key={String(layer.id ?? layer.label ?? "layer")} className="secondaryPanel">
            <p className="micro">{String(layer.label ?? layer.id ?? "layer")}</p>
            <p className="mutedLine">{Array.isArray(layer.shape) ? (layer.shape as number[]).join(" x ") : "shape unavailable"}</p>
            <p className="mutedLine">mean {typeof layer.mean === "number" ? formatNumber(layer.mean as number, 3) : "n/a"} · std {typeof layer.std === "number" ? formatNumber(layer.std as number, 3) : "n/a"}</p>
            <div className="comparisonGrid">
              {slices.slice(0, 2).map((slice, index) => (
                <div key={index}>
                  <ColorHeatmap grid={slice} map="plasma" label={`${String(layer.label ?? layer.id ?? "layer")} preview ${index + 1}`} />
                </div>
              ))}
            </div>
          </article>
        );
      })}
    </div>
  );
}

function ActivationCinema({
  payload,
  step,
}: {
  payload: Record<string, unknown>;
  step: number;
}) {
  const frames = Array.isArray(payload.activation_frames) ? payload.activation_frames as Array<Record<string, unknown>> : [];
  if (frames.length === 0) return <div className="emptyChart">No activation rollout frames were exported for this operator.</div>;
  const frame = frames[Math.min(step, frames.length - 1)] ?? frames[0];
  return (
    <div className="physicsRoomStack">
      <p className="mutedLine">Activation cinema · step {String(frame.step ?? 0)}</p>
      <ActivationAtlas payload={{ layers: Array.isArray(frame.layers) ? frame.layers : [] }} />
    </div>
  );
}

function LatentStageCinema({
  payload,
  step,
}: {
  payload: Record<string, unknown>;
  step: number;
}) {
  const frames = Array.isArray(payload.latent_frames) ? payload.latent_frames as Array<Record<string, unknown>> : [];
  if (frames.length === 0) return <div className="emptyChart">No latent rollout frames were exported for this operator.</div>;
  const frame = frames[Math.min(step, frames.length - 1)] ?? frames[0];
  const stages = Array.isArray(frame.stages) ? frame.stages as Array<Record<string, unknown>> : [];
  if (stages.length === 0) return <div className="emptyChart">No latent stages were recorded for this rollout step.</div>;
  const maxNorm = Math.max(...stages.map((stage) => typeof stage.l2_norm === "number" ? stage.l2_norm as number : 0), 1e-6);
  return (
    <div className="physicsMetricRows">
      {stages.map((stage, index) => (
        <div key={`${String(stage.label ?? index)}`} className="physicsMetricRow">
          <div className="physicsMetricRowHeader">
            <strong>{String(stage.label ?? `stage_${index}`)}</strong>
            <span>step {String(frame.step ?? 0)}</span>
          </div>
          <div className="physicsMetricBars">
            <div className="physicsMetricBarGroup">
              <span>energy</span>
              <div className="physicsMetricBarTrack"><div className="physicsMetricBar hybridBar" style={{ width: `${((typeof stage.l2_norm === "number" ? stage.l2_norm as number : 0) / maxNorm) * 100}%` }} /></div>
              <small>{typeof stage.l2_norm === "number" ? formatNumber(stage.l2_norm as number, 3) : "n/a"}</small>
            </div>
          </div>
          <p className="mutedLine">mean {typeof stage.mean === "number" ? formatNumber(stage.mean as number, 3) : "n/a"} · std {typeof stage.std === "number" ? formatNumber(stage.std as number, 3) : "n/a"}</p>
        </div>
      ))}
    </div>
  );
}

function flattenNumericSignals(value: unknown, prefix = ""): Array<{ label: string; value: number }> {
  if (typeof value === "number" && Number.isFinite(value)) return [{ label: prefix || "signal", value }];
  if (!value || typeof value !== "object") return [];
  return Object.entries(value as Record<string, unknown>).flatMap(([key, nested]) =>
    flattenNumericSignals(nested, prefix ? `${prefix}.${key}` : key),
  );
}

function ConstraintFrameCinema({
  payload,
  step,
}: {
  payload: Record<string, unknown>;
  step: number;
}) {
  const frames = Array.isArray(payload.constraint_frames) ? payload.constraint_frames as Array<Record<string, unknown>> : [];
  if (frames.length === 0) return <div className="emptyChart">No per-step constraint activations were exported for this operator.</div>;
  const frame = frames[Math.min(step, frames.length - 1)] ?? frames[0];
  const signals = flattenNumericSignals(frame.constraints).slice(0, 10);
  if (signals.length === 0) return <div className="emptyChart">This rollout step has no numeric constraint activations.</div>;
  const maxValue = Math.max(...signals.map((signal) => Math.abs(signal.value)), 1e-6);
  return (
    <div className="physicsMetricRows">
      {signals.map((signal) => (
        <div key={signal.label} className="physicsMetricRow">
          <div className="physicsMetricRowHeader">
            <strong>{signal.label.replaceAll("_", " ")}</strong>
            <span>step {String(frame.step ?? 0)}</span>
          </div>
          <div className="physicsMetricBarTrack">
            <div className="physicsMetricBar hybridBar" style={{ width: `${(Math.abs(signal.value) / maxValue) * 100}%` }} />
          </div>
          <small>{formatNumber(signal.value, 4)}</small>
        </div>
      ))}
    </div>
  );
}

function RolloutDynamics({ payload }: { payload: Record<string, unknown> }) {
  const points = Array.isArray(payload.points) ? payload.points as Array<Record<string, unknown>> : [];
  const fieldRollout = Array.isArray(payload.field_rollout) ? payload.field_rollout as Array<Record<string, unknown>> : [];
  if (points.length === 0) {
    return <div className="emptyChart">No rollout trajectory was exported for this operator.</div>;
  }
  return (
    <div className="physicsRoomStack">
      <ProjectionPlot payload={{ ...payload, projection_method: payload.projection_method ?? "autoregressive_rollout_error_trace" }} title="Rollout degradation" />
      <div className="detailList compactDetailList">
        {fieldRollout.slice(0, 4).map((point) => (
          <div key={String(point.step ?? "step")}>
            <dt>step {String(point.step ?? "0")}</dt>
            <dd>{Object.entries((point.values as Record<string, unknown>) ?? {}).slice(0, 4).map(([key, value]) => `${key}: ${typeof value === "number" ? formatNumber(value as number, 3) : "n/a"}`).join(" · ")}</dd>
          </div>
        ))}
      </div>
    </div>
  );
}

function DiagnosticSliceTriptych({
  payload,
  title,
}: {
  payload: Record<string, unknown>;
  title: string;
}) {
  const truth = readGrid(payload, "ground_truth");
  const classical = readGrid(payload, "classical");
  const hybrid = readGrid(payload, "hybrid");
  if (!truth && !classical && !hybrid) {
    return <UnavailablePanel title={title} note="No diagnostic slice payload is available." />;
  }
  return (
    <div className="physicsRoomStack">
      <p className="mutedLine">{String(payload.kind ?? title).replaceAll("_", " ")}</p>
      <div className="comparisonGrid comparisonGridSecondary">
        <article className="secondaryPanel">
          <p className="micro">Ground truth</p>
          {truth ? <ColorHeatmap grid={truth} map="magma" label={`${title} truth`} /> : <UnavailablePanel title="Ground truth" note="Unavailable" />}
        </article>
        <article className="secondaryPanel">
          <p className="micro">Classical</p>
          {classical ? <ColorHeatmap grid={classical} map="viridis" label={`${title} classical`} /> : <UnavailablePanel title="Classical" note="Unavailable" />}
        </article>
        <article className="secondaryPanel">
          <p className="micro">Physics NN</p>
          {hybrid ? <ColorHeatmap grid={hybrid} map="plasma" label={`${title} hybrid`} /> : <UnavailablePanel title="Physics NN" note="Unavailable" />}
        </article>
      </div>
    </div>
  );
}

function SpectrumChart({ payload }: { payload: Record<string, unknown> }) {
  const truth = Array.isArray((payload.ground_truth as Record<string, unknown> | undefined)?.energy)
    ? ((payload.ground_truth as Record<string, unknown>).energy as number[])
    : [];
  const classical = Array.isArray((payload.classical as Record<string, unknown> | undefined)?.energy)
    ? ((payload.classical as Record<string, unknown>).energy as number[])
    : [];
  const hybrid = Array.isArray((payload.hybrid as Record<string, unknown> | undefined)?.energy)
    ? ((payload.hybrid as Record<string, unknown>).energy as number[])
    : [];
  const maxLen = Math.max(truth.length, classical.length, hybrid.length);
  if (maxLen === 0) return <UnavailablePanel title="Energy spectrum" note="No spectrum payload is available." />;
  const width = 520;
  const height = 220;
  const pad = 28;
  const maxY = Math.max(...truth, ...classical, ...hybrid, 1e-6);
  const renderSeries = (values: number[], color: string) => {
    if (values.length === 0) return null;
    const d = values.map((value, index) => {
      const x = pad + (index / Math.max(maxLen - 1, 1)) * (width - pad * 2);
      const y = height - pad - (value / maxY) * (height - pad * 2);
      return `${index === 0 ? "M" : "L"} ${x} ${y}`;
    }).join(" ");
    return <path d={d} fill="none" stroke={color} strokeWidth="2.5" />;
  };
  return (
    <div className="projectionPanel">
      <svg className="physicsChart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Energy spectrum comparison">
        <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} />
        <line x1={pad} y1={pad} x2={pad} y2={height - pad} />
        {renderSeries(truth, "var(--text-primary)")}
        {renderSeries(classical, "var(--accent-cool)")}
        {renderSeries(hybrid, "var(--signal)")}
      </svg>
      <div className="comparisonMetricList">
        <small>Ground truth</small>
        <small>Classical</small>
        <small>Physics NN</small>
      </div>
      {Array.isArray(payload.notes) ? <p className="mutedLine">{String((payload.notes as string[])[0] ?? "")}</p> : null}
    </div>
  );
}

function CorrectionSummary({ payload }: { payload: Record<string, unknown> }) {
  const rows = Array.isArray(payload.rows) ? payload.rows as Array<Record<string, unknown>> : [];
  if (rows.length === 0) {
    return <div className="emptyChart">No correction summary is available for this operator yet.</div>;
  }
  return (
    <div className="physicsMetricRows">
      {rows.map((row) => {
        const improvement = typeof row.improvement_pct === "number" ? row.improvement_pct as number : null;
        return (
          <div key={String(row.field ?? "field")} className="physicsMetricRow">
            <div className="physicsMetricRowHeader">
              <strong>{String(row.field ?? "field").replaceAll("_", " ")}</strong>
              <span>{improvement !== null ? `${improvement >= 0 ? "+" : ""}${formatNumber(improvement, 1)}% correction efficacy` : "unavailable"}</span>
            </div>
            <p className="mutedLine">
              Classical {typeof row.classical_rel_l2 === "number" ? formatNumber(row.classical_rel_l2 as number, 3) : "n/a"} ·
              Physics NN {typeof row.physics_nn_rel_l2 === "number" ? formatNumber(row.physics_nn_rel_l2 as number, 3) : "n/a"} ·
              Winner {String(row.winner ?? "unknown").replaceAll("_", " ")}
            </p>
          </div>
        );
      })}
    </div>
  );
}

function FieldMetricBars({
  metrics,
}: {
  metrics: Record<string, Record<string, unknown>> | undefined;
}) {
  if (!metrics || Object.keys(metrics).length === 0) {
    return <div className="emptyChart">No per-field comparison metrics were generated for this dataset yet.</div>;
  }
  const rows = Object.entries(metrics).filter(([, value]) => value?.available !== false);
  if (rows.length === 0) {
    return <div className="emptyChart">Per-field metrics are unavailable for the selected comparison.</div>;
  }
  return (
    <div className="physicsMetricRows">
      {rows.map(([field, value]) => {
        const classical = typeof value.classical_rel_l2 === "number" ? value.classical_rel_l2 as number : null;
        const physics = typeof value.physics_nn_rel_l2 === "number" ? value.physics_nn_rel_l2 as number : null;
        const improvement = typeof value.improvement_pct === "number" ? value.improvement_pct as number : null;
        const max = Math.max(classical ?? 0, physics ?? 0, 1e-6);
        return (
          <div key={field} className="physicsMetricRow">
            <div className="physicsMetricRowHeader">
              <strong>{field.replaceAll("_", " ")}</strong>
              <span>{improvement !== null ? `${improvement >= 0 ? "+" : ""}${formatNumber(improvement, 1)}% hybrid` : "report-only"}</span>
            </div>
            <div className="physicsMetricBars">
              <div className="physicsMetricBarGroup">
                <span>Classical</span>
                <div className="physicsMetricBarTrack"><div className="physicsMetricBar classicalBar" style={{ width: `${((classical ?? 0) / max) * 100}%` }} /></div>
                <small>{classical !== null ? formatNumber(classical, 3) : "n/a"}</small>
              </div>
              <div className="physicsMetricBarGroup">
                <span>Physics NN</span>
                <div className="physicsMetricBarTrack"><div className="physicsMetricBar hybridBar" style={{ width: `${((physics ?? 0) / max) * 100}%` }} /></div>
                <small>{physics !== null ? formatNumber(physics, 3) : "n/a"}</small>
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}

function ComparisonMetricPanel({
  title,
  run,
  fieldMetrics,
}: {
  title: string;
  run: PhysicsRunManifest | null | undefined;
  fieldMetrics?: Record<string, unknown>;
}) {
  if (!run) {
    return <UnavailablePanel title={title} note="No run is registered for this slot." />;
  }
  const runFieldMetrics = fieldMetrics ?? {};
  const bestField = Object.entries(runFieldMetrics)
    .filter(([, value]) => typeof (value as { physics_nn_rel_l2?: unknown; classical_rel_l2?: unknown }).physics_nn_rel_l2 === "number" || typeof (value as { physics_nn_rel_l2?: unknown; classical_rel_l2?: unknown }).classical_rel_l2 === "number")
    .slice(0, 3);
  return (
    <div className="comparisonMetricPanel">
      <strong>{run.model_family.replaceAll("_", " ")}</strong>
      <p className="mutedLine">{run.experiment_id}</p>
      <p className="mutedLine">Metric family: {metricFamilyBadge(run.metric_family)}</p>
      <p className="mutedLine">Truth level: {run.comparison_readiness}</p>
      <p className="mutedLine">Failure mode: {run.diagnostics_summary.failure_modes?.[0] ?? "Unavailable"}</p>
      {bestField.length > 0 ? (
        <div className="comparisonMetricList">
          {bestField.map(([field]) => <small key={field}>{field.replaceAll("_", " ")}</small>)}
        </div>
      ) : (
        <small>No direct slice tensor export on this host.</small>
      )}
    </div>
  );
}

function VolumeScene({
  payload,
  timestep,
  sceneKey,
}: {
  payload: Record<string, unknown>;
  timestep: number;
  sceneKey: string;
}) {
  const source = (payload.sources as Record<string, unknown> | undefined)?.ground_truth as Record<string, unknown> | undefined;
  const timepoints = Array.isArray(source?.timepoints) ? source.timepoints as Array<Record<string, unknown>> : [];
  const target = timepoints.find((item) => item.timestep === timestep) ?? timepoints[0];
  const points = Array.isArray(target?.points) ? target?.points as Array<Record<string, number>> : [];
  return (
    <Canvas
      key={sceneKey}
      className="volumeCanvas"
      camera={{ position: [34, 34, 34], fov: 42, near: 0.1, far: 160 }}
      dpr={[1, 1.5]}
      frameloop="demand"
      resize={{ scroll: false, debounce: { resize: 120, scroll: 0 } }}
    >
      <ambientLight intensity={0.9} />
      <pointLight position={[24, 32, 16]} intensity={1.2} />
      {points.map((point, index) => (
        <mesh
          key={index}
          position={[point.x ?? 0, point.y ?? 0, point.z ?? 0]}
          scale={[0.16, 0.16, 0.16]}
        >
          <sphereGeometry args={[1, 8, 8]} />
          <meshStandardMaterial color={colorMap("plasma", Math.min(Math.abs(Number(point.value ?? 0)) / 10, 1))} />
        </mesh>
      ))}
      <OrbitControls enablePan={false} enableDamping dampingFactor={0.08} zoomSpeed={0.55} rotateSpeed={0.55} minDistance={18} maxDistance={72} maxPolarAngle={Math.PI * 0.84} />
    </Canvas>
  );
}

export function PhysicsAiWorkbench({
  summary,
  runDetails,
  streams,
}: {
  summary: WorkbenchSummary;
  runDetails: PhysicsRunDetail[];
  streams: ResearchStream[];
}) {
  const [room, setRoom] = useState<RoomKey>("overview");
  const [runs, setRuns] = useState(summary.runs);
  const [details, setDetails] = useState<Record<string, PhysicsRunDetail>>(
    Object.fromEntries(runDetails.map((detail) => [detail.manifest.run_id, detail])),
  );
  const [selectedRunId, setSelectedRunId] = useState(runDetails[0]?.manifest.run_id ?? "");
  const [selectedComparisonId, setSelectedComparisonId] = useState(summary.comparisons[0]?.comparison_id ?? "");
  const [selectedDatasetId, setSelectedDatasetId] = useState("turbulence_gravity_cooling");
  const [selectedFamily, setSelectedFamily] = useState("classical");
  const [experimentMode, setExperimentMode] = useState("evaluation");
  const [resourcePreset, setResourcePreset] = useState("research_standard");
  const [launchPreview, setLaunchPreview] = useState<PhysicsLaunchPreview | null>(null);
  const [launchState, setLaunchState] = useState<"idle" | "preview" | "launching" | "error">("idle");
  const [resourceOverrides, setResourceOverrides] = useState<ResourcesState>({
    gpu_count: 1,
    cpus: 4,
    memory_gb: 24,
    time_limit: "01:00:00",
    priority_preset: "research_standard",
    environment: "torch-gpu",
  });
  const [selectedField, setSelectedField] = useState("density");
  const [selectedTimestep, setSelectedTimestep] = useState(0);
  const [selectedSliceAxis, setSelectedSliceAxis] = useState("xy");
  const [selectedSliceDepth, setSelectedSliceDepth] = useState(16);
  const [selectedVectorField, setSelectedVectorField] = useState("velocity");
  const [artifactPayload, setArtifactPayload] = useState<Record<string, unknown> | null>(null);
  const [reports, setReports] = useState<Array<Record<string, unknown>>>([]);
  const [architectures, setArchitectures] = useState<PhysicsArchitecture[]>([]);
  const [architectureSection, setArchitectureSection] = useState<ArchitectureSectionKey>("operator_flow");
  const [selectedArchitectureId, setSelectedArchitectureId] = useState("turbulence_hybrid");
  const [architectureStateBundle, setArchitectureStateBundle] = useState<PhysicsModelStateBundle | null>(null);
  const [architectureStatePayloads, setArchitectureStatePayloads] = useState<Record<string, Record<string, unknown> | null>>({});
  const [architectureGraphPayload, setArchitectureGraphPayload] = useState<Record<string, unknown> | null>(null);
  const [architectureTruthPayload, setArchitectureTruthPayload] = useState<Record<string, unknown> | null>(null);
  const [observatoryManifestPayload, setObservatoryManifestPayload] = useState<Record<string, unknown> | null>(null);
  const [observatoryPayloads, setObservatoryPayloads] = useState<Record<string, Record<string, unknown> | null>>({});
  const [observatoryTensorSlices, setObservatoryTensorSlices] = useState<Record<string, Record<string, unknown> | null>>({});
  const [cameraResetNonce, setCameraResetNonce] = useState(0);
  const [isTimelinePlaying, setIsTimelinePlaying] = useState(false);
  const [playbackSpeedMs, setPlaybackSpeedMs] = useState(700);
  const deferredField = useDeferredValue(selectedField);
  const selectedStream = streams.find((stream) => stream.id === "scientific_modeling_agent") ?? null;

  const datasetOptions = useMemo(() => ["turbulence_gravity_cooling", "MHD_64"], []);
  const vectorFieldOptions = useMemo(
    () => (selectedDatasetId === "MHD_64"
      ? [
          { value: "off", label: "off" },
          { value: "velocity", label: "velocity" },
          { value: "magnetic", label: "magnetic" },
        ]
      : [
          { value: "off", label: "off" },
          { value: "velocity", label: "velocity" },
        ]),
    [selectedDatasetId],
  );
  const experiments = useMemo(
    () => summary.experiments.filter((experiment) => experiment.datasetId === selectedDatasetId || experiment.datasetId === "multi"),
    [summary.experiments, selectedDatasetId],
  );
  const selectedExperiment = useMemo(
    () => experiments.find((experiment) => experiment.family === selectedFamily && experiment.experimentMode !== "service")
      ?? experiments.find((experiment) => experiment.id === `run-${selectedDatasetId.toLowerCase().replaceAll("_", "-")}-${selectedFamily}`)
      ?? experiments[0]
      ?? null,
    [experiments, selectedDatasetId, selectedFamily],
  );
  const selectedRun = useMemo(() => {
    const explicit = selectedRunId ? details[selectedRunId] : null;
    if (explicit && explicit.manifest.dataset_id === selectedDatasetId) return explicit;
    const fallbackRunId = summary.latestByDataset[selectedDatasetId]?.run_id ?? "";
    return fallbackRunId ? details[fallbackRunId] ?? null : explicit;
  }, [details, selectedDatasetId, selectedRunId, summary.latestByDataset]);

  const selectedComparison = useMemo(
    () => summary.comparisons.find((comparison) => comparison.comparison_id === selectedComparisonId)
      ?? summary.comparisons.find((comparison) => comparison.dataset_id === selectedDatasetId)
      ?? null,
    [summary.comparisons, selectedComparisonId, selectedDatasetId],
  );

  const comparisonRunList = useMemo(() => {
    if (!selectedComparison) return [];
    return Object.values(selectedComparison.runs);
  }, [selectedComparison]);

  const architectureChoices = useMemo(() => {
    const datasetArchitectures = architectures.filter((architecture) => !architecture.dataset || architecture.dataset === selectedDatasetId || architecture.model_id === "classical_baseline");
    return datasetArchitectures.length > 0 ? datasetArchitectures : architectures;
  }, [architectures, selectedDatasetId]);

  const preferredArchitectureForDataset = useMemo(() => {
    return architectureChoices.find((architecture) =>
      architecture.dataset === selectedDatasetId && architecture.model_id.includes("hybrid"),
    ) ?? architectureChoices.find((architecture) =>
      architecture.model_id.includes("hybrid"),
    ) ?? architectureChoices[0]
      ?? null;
  }, [architectureChoices, selectedDatasetId]);

  const selectedArchitecture = useMemo(() => {
    return architectureChoices.find((architecture) => architecture.model_id === selectedArchitectureId)
      ?? preferredArchitectureForDataset
      ?? architectureChoices[0]
      ?? null;
  }, [architectureChoices, preferredArchitectureForDataset, selectedArchitectureId]);

  const resolvedArchitecture = useMemo(
    () => resolveArchitectureVariant(selectedArchitecture, selectedDatasetId),
    [selectedArchitecture, selectedDatasetId],
  );
  const currentArchitectureStatePath = useMemo(
    () => architectureDatasetPath(resolvedArchitecture, selectedDatasetId),
    [resolvedArchitecture, selectedDatasetId],
  );
  const currentArchitectureGraphPath = useMemo(
    () => architectureGraphPath(selectedArchitecture, selectedDatasetId),
    [selectedArchitecture, selectedDatasetId],
  );
  const currentArchitectureTruthPath = useMemo(
    () => architectureTruthPath(selectedArchitecture, selectedDatasetId),
    [selectedArchitecture, selectedDatasetId],
  );
  const observatoryRunManifest = useMemo(
    () => (room === "comparison" ? selectedComparison?.physics_nn_run ?? selectedRun?.manifest ?? null : selectedRun?.manifest ?? selectedComparison?.physics_nn_run ?? null),
    [room, selectedComparison, selectedRun],
  );
  const currentObservatoryPath = useMemo(() => {
    if (!observatoryRunManifest) return null;
    return typeof observatoryRunManifest.artifact_paths?.research_observatory === "string"
      ? observatoryRunManifest.artifact_paths.research_observatory
      : observatoryManifestPathForRun(observatoryRunManifest);
  }, [observatoryRunManifest]);
  const sliceDepthMaxForQuery = Math.max(
    0,
    Number(
      observatoryTensorSlices.ground_truth?.max_depth
      ?? observatoryTensorSlices.classical?.max_depth
      ?? observatoryTensorSlices.hybrid?.max_depth
      ?? 31,
    ),
  );

  const whatMatters = useMemo(() => {
    const diagnosticSummary = selectedComparison?.diagnostic_summary as Record<string, unknown> | undefined;
    const details = diagnosticSummary?.what_matters as Record<string, unknown> | undefined;
    return {
      didPhysicsBeatClassical: typeof details?.did_physics_nn_beat_classical === "boolean" ? details.did_physics_nn_beat_classical : null,
      whatToRunNext: typeof details?.what_to_run_next === "string" ? details.what_to_run_next : "Export aligned notebook prediction tensors for direct slice/error comparison.",
    };
  }, [selectedComparison]);

  const primaryNotebookRun = comparisonRunList.find((run) => run.manifest.metric_family === "notebook_mse_rel_l2" && String(run.manifest.mode).includes("baseline")) ?? comparisonRunList[0] ?? null;

  const activeFieldBundle = useMemo(() => {
    const comparisonFieldRefs = selectedComparison?.supports_direct_comparison ? selectedComparison.ground_truth_refs?.[deferredField] : null;
    if (comparisonFieldRefs) return comparisonFieldRefs;
    const bundle = (primaryNotebookRun?.comparison_bundle as Record<string, unknown> | null) ?? null;
    if (!bundle) return null;
    const fieldBundle = bundle.field_bundle as Record<string, Record<string, unknown>> | undefined;
    return fieldBundle?.[deferredField] ?? null;
  }, [selectedComparison, primaryNotebookRun, deferredField]);

  const availableTimesteps = useMemo(() => {
    if (!selectedComparison) return [0];
    return Array.isArray(selectedComparison.available_timesteps) && selectedComparison.available_timesteps.length > 0
      ? selectedComparison.available_timesteps
      : [0];
  }, [selectedComparison]);

  const selectedFieldPath = useMemo(() => {
    if (!activeFieldBundle) return null;
    const steps = Array.isArray((activeFieldBundle as { timesteps?: string[] }).timesteps) ? (activeFieldBundle as { timesteps: string[] }).timesteps : [];
    return steps[selectedTimestep] ?? steps[0] ?? null;
  }, [activeFieldBundle, selectedTimestep]);

  const selectedVolumePath = useMemo(() => {
    const comparisonVolume = selectedComparison?.supports_direct_comparison ? selectedComparison.ground_truth_refs?.[deferredField]?.volume : null;
    if (comparisonVolume) return comparisonVolume;
    const bundle = (selectedRun?.comparison_bundle as Record<string, unknown> | null) ?? null;
    const volumeBundle = bundle?.volume_bundle as Record<string, { path?: string }> | undefined;
    return volumeBundle?.[deferredField]?.path ?? null;
  }, [selectedComparison, selectedRun, deferredField]);

  useEffect(() => {
    void fetch("/api/physics-ai/reports")
      .then((response) => response.json())
      .then((payload) => setReports(Array.isArray(payload.result) ? payload.result : []))
      .catch(() => setReports([]));
  }, []);

  useEffect(() => {
    void fetch("/api/physics-ai/architectures")
      .then((response) => response.json())
      .then((payload) => setArchitectures(Array.isArray(payload.result) ? payload.result : []))
      .catch(() => setArchitectures([]));
  }, []);

  useEffect(() => {
    if (!currentArchitectureStatePath) return;
    let cancelled = false;
    void fetch(`/api/physics-ai/visualizations?artifactPath=${encodeURIComponent(currentArchitectureStatePath)}`)
      .then((response) => response.json())
      .then(async (payload: { result?: PhysicsModelStateBundle }) => {
        if (cancelled || !payload.result?.paths) {
          if (!cancelled) {
            setArchitectureStateBundle(null);
            setArchitectureStatePayloads({});
          }
          return;
        }
        setArchitectureStateBundle(payload.result);
        const entries = await Promise.all(
          Object.entries(payload.result.paths).map(async ([key, path]) => {
            try {
              const artifactResponse = await fetch(`/api/physics-ai/visualizations?artifactPath=${encodeURIComponent(path)}`);
              const artifactPayload = await artifactResponse.json() as { result?: Record<string, unknown> };
              return [key, artifactPayload.result ?? null] as const;
            } catch {
              return [key, null] as const;
            }
          }),
        );
        if (!cancelled) setArchitectureStatePayloads(Object.fromEntries(entries));
      })
      .catch(() => {
        if (!cancelled) {
          setArchitectureStateBundle(null);
          setArchitectureStatePayloads({});
        }
      });
    return () => {
      cancelled = true;
    };
  }, [currentArchitectureStatePath]);

  useEffect(() => {
    if (!currentArchitectureGraphPath) return;
    let cancelled = false;
    void fetch(`/api/physics-ai/visualizations?artifactPath=${encodeURIComponent(currentArchitectureGraphPath)}`)
      .then((response) => response.json())
      .then((payload: { result?: Record<string, unknown> }) => {
        if (!cancelled) setArchitectureGraphPayload(payload.result ?? null);
      })
      .catch(() => {
        if (!cancelled) setArchitectureGraphPayload(null);
      });
    return () => {
      cancelled = true;
    };
  }, [currentArchitectureGraphPath]);

  useEffect(() => {
    if (!currentArchitectureTruthPath) return;
    let cancelled = false;
    void fetch(`/api/physics-ai/visualizations?artifactPath=${encodeURIComponent(currentArchitectureTruthPath)}`)
      .then((response) => response.json())
      .then((payload: { result?: Record<string, unknown> }) => {
        if (!cancelled) setArchitectureTruthPayload(payload.result ?? null);
      })
      .catch(() => {
        if (!cancelled) setArchitectureTruthPayload(null);
      });
    return () => {
      cancelled = true;
    };
  }, [currentArchitectureTruthPath]);

  useEffect(() => {
    if (!currentObservatoryPath) return;
    const observatoryPath: string = currentObservatoryPath;
    let cancelled = false;
    async function loadObservatory() {
      try {
        const manifestResponse = await fetch(`/api/physics-ai/visualizations?artifactPath=${encodeURIComponent(observatoryPath)}`);
        const manifestPayload = await manifestResponse.json() as { result?: Record<string, unknown> };
        const manifest = manifestPayload.result ?? null;
        if (!manifest || cancelled) {
          if (!cancelled) {
            setObservatoryManifestPayload(null);
            setObservatoryPayloads({});
          }
          return;
        }
        if (!cancelled) setObservatoryManifestPayload(manifest);
        const paths = manifest.paths as Record<string, unknown> | undefined;
        const slicePaths = (paths?.slices as Record<string, Record<string, string>> | undefined)?.[deferredField] ?? {};
        const requests: Array<[string, string]> = [
          ...Object.entries(slicePaths).map(([key, value]) => [`slice:${key}`, value] as [string, string]),
          ...Object.entries((paths?.rollouts as Record<string, string> | undefined) ?? {}).map(([key, value]) => [`rollout:${key}`, value] as [string, string]),
          ...Object.entries((paths?.diagnostics as Record<string, string> | undefined) ?? {}).map(([key, value]) => [`diagnostic:${key}`, value] as [string, string]),
          ...Object.entries((paths?.topology as Record<string, string> | undefined) ?? {}).map(([key, value]) => [`topology:${key}`, value] as [string, string]),
          ...Object.entries((paths?.latent_geometry as Record<string, string> | undefined) ?? {}).map(([key, value]) => [`latent:${key}`, value] as [string, string]),
          ...Object.entries((paths?.reports as Record<string, string> | undefined) ?? {}).map(([key, value]) => [`report:${key}`, value] as [string, string]),
          ...Object.entries((paths?.activations as Record<string, string> | undefined) ?? {}).map(([key, value]) => [`activation:${key}`, value] as [string, string]),
        ];
        const entries = await Promise.all(requests.map(async ([key, value]) => {
          try {
            const response = await fetch(`/api/physics-ai/visualizations?artifactPath=${encodeURIComponent(value)}`);
            const payload = await response.json() as { result?: Record<string, unknown> };
            return [key, payload.result ?? null] as const;
          } catch {
            return [key, null] as const;
          }
        }));
        if (!cancelled) setObservatoryPayloads(Object.fromEntries(entries));
      } catch {
        if (!cancelled) {
          setObservatoryManifestPayload(null);
          setObservatoryPayloads({});
        }
      }
    }
    void loadObservatory();
    return () => {
      cancelled = true;
    };
  }, [currentObservatoryPath, deferredField]);

  useEffect(() => {
    if (!observatoryManifestPayload || !observatoryRunManifest) return;
    const tensorPaths = (observatoryManifestPayload.paths as Record<string, unknown> | undefined)?.tensors as Record<string, string> | undefined;
    if (!tensorPaths) return;
    const requests = Object.entries(tensorPaths).map(async ([key, tensorPath]) => {
      try {
        const response = await fetch(
          `/api/physics-ai/visualizations?tensorPath=${encodeURIComponent(tensorPath)}&datasetId=${encodeURIComponent(observatoryRunManifest.dataset_id)}&field=${encodeURIComponent(deferredField)}&plane=${encodeURIComponent(selectedSliceAxis)}&depth=${Math.min(selectedSliceDepth, sliceDepthMaxForQuery)}&vectorField=${encodeURIComponent(selectedVectorField)}`,
        );
        const payload = await response.json() as { result?: Record<string, unknown> };
        return [key, payload.result ?? null] as const;
      } catch {
        return [key, null] as const;
      }
    });
    let cancelled = false;
    void Promise.all(requests).then((entries) => {
      if (!cancelled) setObservatoryTensorSlices(Object.fromEntries(entries));
    });
    return () => {
      cancelled = true;
    };
  }, [deferredField, observatoryManifestPayload, observatoryRunManifest, selectedSliceAxis, selectedSliceDepth, selectedVectorField, sliceDepthMaxForQuery]);

  const selectedVisualizationPath = room === "visualization" ? selectedVolumePath : selectedFieldPath;

  useEffect(() => {
    if (!selectedVisualizationPath) return;
    let cancelled = false;
    void fetch(`/api/physics-ai/visualizations?artifactPath=${encodeURIComponent(selectedVisualizationPath)}`)
      .then((response) => response.json())
      .then((payload: { result?: Record<string, unknown> }) => {
        if (!cancelled) setArtifactPayload(payload.result ?? null);
      })
      .catch(() => {
        if (!cancelled) setArtifactPayload(null);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedVisualizationPath]);

  useEffect(() => {
    if (!isTimelinePlaying || availableTimesteps.length <= 1) return;
    const timer = window.setInterval(() => {
      setSelectedTimestep((current) => (current + 1) % availableTimesteps.length);
    }, playbackSpeedMs);
    return () => window.clearInterval(timer);
  }, [availableTimesteps.length, isTimelinePlaying, playbackSpeedMs]);

  const visibleArtifactPayload = selectedVisualizationPath ? artifactPayload : null;
  const comparisonSlicePayload = room === "comparison" && visibleArtifactPayload && "available_sources" in visibleArtifactPayload
    ? visibleArtifactPayload
    : null;

  const directComparisonAvailable = Boolean((comparisonSlicePayload as { available_sources?: Record<string, boolean> } | null)?.available_sources?.classical_prediction)
    && Boolean((comparisonSlicePayload as { available_sources?: Record<string, boolean> } | null)?.available_sources?.physics_prediction);
  const classicalGrid = readGrid(comparisonSlicePayload as Record<string, unknown> | null, "classical_prediction");
  const physicsGrid = readGrid(comparisonSlicePayload as Record<string, unknown> | null, "physics_prediction");
  const classicalErrorGrid = readGrid(comparisonSlicePayload as Record<string, unknown> | null, "classical_error");
  const physicsErrorGrid = readGrid(comparisonSlicePayload as Record<string, unknown> | null, "physics_error");
  const improvementGrid = readGrid(comparisonSlicePayload as Record<string, unknown> | null, "relative_improvement");
  const firstGrid = visibleArtifactPayload && Array.isArray(visibleArtifactPayload.timesteps)
    ? (visibleArtifactPayload.timesteps[selectedTimestep] ?? visibleArtifactPayload.timesteps[0]) as number[][]
    : readGrid(comparisonSlicePayload as Record<string, unknown> | null, "ground_truth");
  const activeArchitectureStateBundle = currentArchitectureStatePath ? architectureStateBundle : null;
  const activeArchitectureStatePayloads = currentArchitectureStatePath ? architectureStatePayloads : {};
  const activationIndexPayload = activeArchitectureStatePayloads.activations ?? null;
  const latentProjectionPayload = activeArchitectureStatePayloads.latent_states ?? null;
  const hiddenRolloutPayload = activeArchitectureStatePayloads.hidden_rollouts ?? null;
  const correctionSummaryPayload = activeArchitectureStatePayloads.correction_fields ?? null;
  const constraintSummaryPayload = activeArchitectureStatePayloads.constraint_metrics ?? null;
  const failureSummaryPayload = activeArchitectureStatePayloads.failure_modes ?? null;
  const phaseSpaceProxyPayload = activeArchitectureStatePayloads.phase_space_proxy ?? null;
  const observatoryGroundTruthPayload = observatoryPayloads["slice:ground_truth"] ?? null;
  const observatoryClassicalPayload = observatoryPayloads["slice:classical"] ?? null;
  const observatoryHybridPayload = observatoryPayloads["slice:hybrid"] ?? null;
  const observatoryCorrectionPayload = observatoryPayloads["slice:correction"] ?? null;
  const observatoryImprovementPayload = observatoryPayloads["slice:improvement"] ?? null;
  const observatoryClassicalErrorPayload = observatoryPayloads["slice:classical_error"] ?? null;
  const observatoryHybridErrorPayload = observatoryPayloads["slice:hybrid_error"] ?? null;
  const observatoryRolloutPayload = observatoryPayloads["rollout:trajectory_data"] ?? null;
  const observatoryRolloutMetricsPayload = observatoryPayloads["rollout:rollout_metrics"] ?? null;
  const observatoryDivergencePayload = observatoryPayloads["diagnostic:divergence"] ?? null;
  const observatoryVorticityPayload = observatoryPayloads["diagnostic:vorticity"] ?? null;
  const observatoryConservationPayload = observatoryPayloads["diagnostic:conservation"] ?? null;
  const observatorySpectrumPayload = observatoryPayloads["diagnostic:energy_spectrum"] ?? null;
  const observatoryTopologyAttractors = observatoryPayloads["topology:attractors"] ?? null;
  const observatoryTopologyPhase = observatoryPayloads["topology:phase_space"] ?? null;
  const observatoryTopologyPersistence = observatoryPayloads["topology:persistence_proxy"] ?? null;
  const observatoryVerdictPayload = observatoryPayloads["report:verdict"] ?? null;
  const activeArchitectureGraphPayload = currentArchitectureGraphPath ? architectureGraphPayload : null;
  const activeArchitectureTruthPayload = currentArchitectureTruthPath ? architectureTruthPayload : null;
  const observatoryActivationEncoder = observatoryPayloads["activation:encoder"] ?? null;
  const observatoryActivationLatent = observatoryPayloads["activation:latent"] ?? null;
  const observatoryActivationDecoder = observatoryPayloads["activation:decoder"] ?? null;
  const observatoryActivationCorrection = observatoryPayloads["activation:correction"] ?? null;
  const tensorGroundTruthPayload = observatoryTensorSlices.ground_truth ?? null;
  const tensorClassicalPayload = observatoryTensorSlices.classical ?? null;
  const tensorHybridPayload = observatoryTensorSlices.hybrid ?? null;
  const tensorCorrectionPayload = observatoryTensorSlices.correction ?? null;
  const tensorImprovementPayload = observatoryTensorSlices.improvement ?? null;
  const tensorClassicalErrorPayload = observatoryTensorSlices.classical_error ?? null;
  const tensorHybridErrorPayload = observatoryTensorSlices.hybrid_error ?? null;
  const truthVectorPayload = tensorGroundTruthPayload ?? observatoryGroundTruthPayload;
  const classicalVectorPayload = tensorClassicalPayload ?? observatoryClassicalPayload;
  const hybridVectorPayload = tensorHybridPayload ?? observatoryHybridPayload;
  const activeSliceDepthMax = Math.max(
    0,
    Number(
      tensorGroundTruthPayload?.max_depth
      ?? tensorClassicalPayload?.max_depth
      ?? tensorHybridPayload?.max_depth
      ?? sliceDepthMaxForQuery,
    ),
  );
  const datasetClassicalArchitecture = useMemo(() => {
    const classical = architectures.find((architecture) => architecture.model_id === "classical_baseline") ?? null;
    return resolveArchitectureVariant(classical, selectedDatasetId);
  }, [architectures, selectedDatasetId]);
  const architectureTimelinePayload = (payloadAvailable(hiddenRolloutPayload) ? hiddenRolloutPayload : payloadAvailable(observatoryRolloutPayload) ? observatoryRolloutPayload : null) as Record<string, unknown> | null;
  const architectureFrameCount = Math.max(
    Array.isArray(architectureTimelinePayload?.activation_frames) ? (architectureTimelinePayload?.activation_frames as Array<unknown>).length : 0,
    Array.isArray(architectureTimelinePayload?.latent_frames) ? (architectureTimelinePayload?.latent_frames as Array<unknown>).length : 0,
    Array.isArray(architectureTimelinePayload?.constraint_frames) ? (architectureTimelinePayload?.constraint_frames as Array<unknown>).length : 0,
  );
  const architectureStep = Math.min(selectedTimestep, Math.max(architectureFrameCount - 1, 0));

  async function renderLaunchPreview() {
    if (!selectedExperiment) return;
    setLaunchState("preview");
    try {
      const response = await fetch("/api/physics-ai/launch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          experimentId: selectedExperiment.id,
          renderOnly: true,
          resourcePreset,
          experimentMode,
          resourceOverrides,
        }),
      });
      const payload = await response.json() as { ok: boolean; result?: PhysicsLaunchPreview };
      if (!payload.ok || !payload.result) throw new Error("preview");
      setLaunchPreview(payload.result);
      setLaunchState("idle");
    } catch {
      setLaunchState("error");
    }
  }

  async function launchExperiment(experimentId: string) {
    setLaunchState("launching");
    try {
      const response = await fetch("/api/physics-ai/launch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          experimentId,
          resourcePreset,
          experimentMode,
          resourceOverrides,
        }),
      });
      const payload = await response.json() as { ok: boolean; preview?: PhysicsLaunchPreview; result?: PhysicsRunManifest };
      if (!payload.ok || !payload.result) throw new Error("launch");
      if (payload.preview) setLaunchPreview(payload.preview);
      const nextRuns = [payload.result, ...runs];
      setRuns(nextRuns);
      const detailResponse = await fetch(`/api/physics-ai/runs?runId=${encodeURIComponent(payload.result.run_id)}`);
      const detailPayload = await detailResponse.json() as { result?: PhysicsRunDetail };
      if (detailPayload.result) {
        setDetails((current) => ({ ...current, [detailPayload.result!.manifest.run_id]: detailPayload.result! }));
        setSelectedRunId(detailPayload.result.manifest.run_id);
      }
      setRoom("reports");
      setLaunchState("idle");
    } catch {
      setLaunchState("error");
    }
  }

  const quickActions = [
    { label: "Run turbulence baseline", experimentId: "run-turbulence-baseline" },
    { label: "Run turbulence hybrid", experimentId: "run-turbulence-hybrid" },
    { label: "Run MHD baseline", experimentId: "run-mhd-baseline" },
    { label: "Run MHD hybrid", experimentId: "run-mhd-hybrid" },
  ];

  return (
    <section className="panel physicsWorkbench">
      <PanelHeader
        eyebrow="PHYSICS-AI WORKBENCH V2"
        title="Scientific Comparison and Interpretability Workbench"
        subtitle="A bounded HPC-native research surface for truthful physics ML comparison, diagnostics, visualization, and run memory."
        status={String(summary.runtime.status ?? "offline").toUpperCase()}
      />

      <div className="roomTabs">
        {ROOMS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            className={room === tab.id ? "roomTab activeRoomTab" : "roomTab"}
            onClick={() => setRoom(tab.id)}
          >
            {room === tab.id ? <motion.span layoutId="physics-room-indicator" className="tabIndicatorGlow" aria-hidden="true" /> : null}
            {tab.label}
          </button>
        ))}
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={room}
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -8 }}
          transition={{ duration: 0.18, ease: "easeOut" }}
        >
          {room === "overview" ? (
            <div className="physicsRoomStack">
              <div className="metricGrid physicsMetricGrid">
                <MetricPanel label="Physics server" value={String(summary.runtime.status ?? "offline")} note={String(summary.runtime.url ?? "")} />
                <MetricPanel label="Active jobs" value={String((summary.runtime.counts_by_status?.running ?? 0) + (summary.runtime.counts_by_status?.queued ?? 0))} note={`Node ${String(summary.runtime.node ?? "unknown")}`} />
                <MetricPanel label="Completed" value={String(summary.runtime.counts_by_status?.report_only ?? 0)} note={`Updated ${formatDate(String(summary.runtime.updated_at ?? ""))}`} />
                <MetricPanel label="Current stage" value={String(summary.runtime.current_experiment?.stage ?? "idle")} note={String(summary.runtime.current_experiment?.dataset ?? "no active dataset")} />
              </div>

              <div className="physicsCardGrid">
                {datasetOptions.map((datasetId) => {
                  const dataset = summary.datasetSummaries[datasetId];
                  return (
                    <article className="primaryPanel" key={datasetId}>
                      <p className="micro">{datasetId}</p>
                      <h3>{dataset?.best_model ?? "Unavailable"}</h3>
                      <p className="mutedLine">
                        Improvement: {dataset?.relative_gain_vs_classical !== null && dataset?.relative_gain_vs_classical !== undefined
                          ? `${dataset.relative_gain_vs_classical >= 0 ? "+" : ""}${formatNumber(dataset.relative_gain_vs_classical, 1)}% vs classical`
                          : "direct gain unavailable"}
                      </p>
                      <p className="mutedLine">Failure: {dataset?.failure_mode ?? "Unavailable"}</p>
                      <p className="mutedLine">{confidenceBadge(dataset?.confidence)}</p>
                      <p className="mutedLine">Last run: {formatElapsed(dataset?.last_run_at)}</p>
                    </article>
                  );
                })}
                <article className="secondaryPanel">
                  <p className="micro">Science agent</p>
                  <h3>{selectedStream?.name ?? "Scientific agent prototype"}</h3>
                  <p className="mutedLine">Status: {selectedStream?.status.replaceAll("_", " ") ?? "prototype"}</p>
                  <p className="mutedLine">Visible here for future physics hooks, but not a launch surface in v2.</p>
                </article>
              </div>

              <div className="physicsCardGrid">
                <article className="warningPanel">
                  <p className="micro">Research attention</p>
                  <div className="attentionList">
                    {summary.attentionItems.length === 0 ? <p className="mutedLine">No derived attention signals yet.</p> : summary.attentionItems.slice(0, 8).map((item, index) => (
                      <div className={`attentionItem ${scoreSeverityClass(item.severity)}`} key={`${item.message}-${index}`}>
                        <strong>{item.severity === "warning" ? "Warning" : "Signal"}</strong>
                        <p>{item.message}</p>
                      </div>
                    ))}
                  </div>
                </article>
                <article className="interactivePanel">
                  <p className="micro">Quick actions</p>
                  <div className="quickActionGrid">
                    {quickActions.map((action) => (
                      <ActionButton key={action.experimentId} type="button" onClick={() => void launchExperiment(action.experimentId)}>
                        {action.label}
                      </ActionButton>
                    ))}
                    <ActionButton type="button" tone="secondary" className="subtleButton" onClick={() => setRoom("comparison")}>Compare latest runs</ActionButton>
                    <ActionButton type="button" tone="secondary" className="subtleButton" onClick={() => setRoom("visualization")}>Open visualization</ActionButton>
                  </div>
                </article>
              </div>
            </div>
          ) : null}

          {room === "experiments" ? (
            <div className="physicsRoomStack">
              <div className="physicsLauncherGrid">
                <article className="interactivePanel">
                  <p className="micro">Experiment launcher</p>
                  <div className="physicsFormGrid">
                    <label className="filterControl">
                      <span>Dataset</span>
                      <select value={selectedDatasetId} onChange={(event) => {
                        const nextDatasetId = event.target.value;
                        setSelectedDatasetId(nextDatasetId);
                        setSelectedVectorField(nextDatasetId === "MHD_64" ? "magnetic" : "velocity");
                        setSelectedField(FIELD_PREFERENCE[nextDatasetId]?.[0] ?? "density");
                        setSelectedComparisonId(summary.comparisons.find((comparison) => comparison.dataset_id === nextDatasetId)?.comparison_id ?? "");
                        setSelectedTimestep(0);
                      }}>
                        {datasetOptions.map((datasetId) => <option key={datasetId} value={datasetId}>{datasetId}</option>)}
                      </select>
                    </label>
                    <label className="filterControl">
                      <span>Model family</span>
                      <select value={selectedFamily} onChange={(event) => setSelectedFamily(event.target.value)}>
                        <option value="classical">Classical baseline</option>
                        <option value="physics_hybrid">Physics hybrid</option>
                        <option value="fno">FNO</option>
                        <option value="tfno">TFNO</option>
                        <option value="convnext_unet">ConvNext U-Net</option>
                      </select>
                    </label>
                    <label className="filterControl">
                      <span>Experiment mode</span>
                      <select value={experimentMode} onChange={(event) => setExperimentMode(event.target.value)}>
                        <option value="training">training</option>
                        <option value="evaluation">evaluation</option>
                        <option value="comparison">comparison</option>
                        <option value="rollout">rollout</option>
                      </select>
                    </label>
                    <label className="filterControl">
                      <span>Resource preset</span>
                      <select value={resourcePreset} onChange={(event) => {
                        const nextPreset = event.target.value;
                        setResourcePreset(nextPreset);
                        if (selectedExperiment?.resourcePresets[nextPreset]) {
                          setResourceOverrides({
                            ...selectedExperiment.resourcePresets[nextPreset],
                            priority_preset: nextPreset,
                          });
                        }
                      }}>
                        <option value="quick_debug">Quick debug</option>
                        <option value="research_standard">Research standard</option>
                        <option value="heavy_training">Heavy training</option>
                        <option value="multi_gpu">Multi-GPU</option>
                      </select>
                    </label>
                  </div>

                  <div className="physicsFormGrid compactPhysicsFormGrid">
                    <label className="evalControl">
                      <span>GPU count</span>
                      <input type="number" min={0} value={resourceOverrides.gpu_count} onChange={(event) => setResourceOverrides((current) => ({ ...current, gpu_count: Number(event.target.value) || 0 }))} />
                    </label>
                    <label className="evalControl">
                      <span>CPU count</span>
                      <input type="number" min={1} value={resourceOverrides.cpus} onChange={(event) => setResourceOverrides((current) => ({ ...current, cpus: Number(event.target.value) || 1 }))} />
                    </label>
                    <label className="evalControl">
                      <span>Memory</span>
                      <input type="number" min={1} value={resourceOverrides.memory_gb} onChange={(event) => setResourceOverrides((current) => ({ ...current, memory_gb: Number(event.target.value) || 1 }))} />
                    </label>
                    <label className="evalControl launcherTextControl">
                      <span>Wall time</span>
                      <input type="text" value={resourceOverrides.time_limit} onChange={(event) => setResourceOverrides((current) => ({ ...current, time_limit: event.target.value }))} />
                    </label>
                  </div>

                  <div className="evalButtonRow">
                    <ActionButton type="button" tone="secondary" onClick={() => void renderLaunchPreview()} disabled={!selectedExperiment || launchState === "preview" || launchState === "launching"} busy={launchState === "preview"}>
                      {launchState === "preview" ? "Rendering..." : "Render before submit"}
                    </ActionButton>
                    <ActionButton type="button" onClick={() => selectedExperiment && void launchExperiment(selectedExperiment.id)} disabled={!selectedExperiment || launchState === "launching"} busy={launchState === "launching"}>
                      {launchState === "launching" ? "Launching..." : "Launch experiment"}
                    </ActionButton>
                  </div>
                  {launchState === "error" ? <p className="warningText">The launch or preview request failed. Check the physics runtime logs.</p> : null}
                </article>

                <article className="secondaryPanel">
                  <p className="micro">Rendered configuration</p>
                  {launchPreview ? <pre className="jsonBlock">{launchPreview.rendered_yaml}</pre> : <div className="emptyChart">Render a launch preview to inspect the exact dataset, family, resources, and wall-time request.</div>}
                </article>
              </div>

              <article className="primaryPanel">
                <p className="micro">Active runs table</p>
                <div className="tableWrap">
                  <table className="physicsTable">
                    <thead>
                      <tr>
                        <th>Run ID</th>
                        <th>Dataset</th>
                        <th>Model</th>
                        <th>Status</th>
                        <th>GPU</th>
                        <th>Elapsed</th>
                        <th>ETA</th>
                        <th>Loss</th>
                        <th>Diagnostics</th>
                        <th>Actions</th>
                      </tr>
                    </thead>
                    <tbody>
                      {runs.slice(0, 12).map((run) => (
                        <tr key={run.run_id}>
                          <td>{run.run_id.slice(0, 8)}</td>
                          <td>{run.dataset_id}</td>
                          <td>{run.model_family.replaceAll("_", " ")}</td>
                          <td>{run.status}</td>
                          <td>{String(run.hpc_resources.gpu_count ?? 0)}</td>
                          <td>{formatDate(run.updated_at)}</td>
                          <td>{run.status === "running" ? "pending" : "n/a"}</td>
                          <td>{run.metric_family === "notebook_mse_rel_l2" ? "MSE/rel-L2" : "VRMSE"}</td>
                          <td>{run.diagnostics_summary.failure_modes?.[0] ?? "Unavailable"}</td>
                          <td>
                            <div className="tableActions">
                              <button type="button" onClick={() => { setSelectedRunId(run.run_id); setRoom("reports"); }}>View</button>
                              <button type="button" disabled>Stop</button>
                              <button type="button" onClick={() => { setSelectedDatasetId(run.dataset_id); setSelectedVectorField(run.dataset_id === "MHD_64" ? "magnetic" : "velocity"); setRoom("comparison"); }}>Compare</button>
                              <button type="button" onClick={() => { setSelectedRunId(run.run_id); setRoom("reports"); }}>Open report</button>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </article>
            </div>
          ) : null}

          {room === "comparison" ? (
            <div className="physicsRoomStack">
              <div className="comparisonToolbar">
                <label className="filterControl">
                  <span>Dataset</span>
                  <select value={selectedDatasetId} onChange={(event) => {
                    const nextDatasetId = event.target.value;
                    setSelectedDatasetId(nextDatasetId);
                    setSelectedVectorField(nextDatasetId === "MHD_64" ? "magnetic" : "velocity");
                    setSelectedField(FIELD_PREFERENCE[nextDatasetId]?.[0] ?? "density");
                    setSelectedComparisonId(summary.comparisons.find((comparison) => comparison.dataset_id === nextDatasetId)?.comparison_id ?? "");
                    setSelectedTimestep(0);
                  }}>
                    {datasetOptions.map((datasetId) => <option key={datasetId} value={datasetId}>{datasetId}</option>)}
                  </select>
                </label>
                <label className="filterControl">
                  <span>Comparison set</span>
                  <select value={selectedComparison?.comparison_id ?? ""} onChange={(event) => setSelectedComparisonId(event.target.value)}>
                    {summary.comparisons.filter((comparison) => comparison.dataset_id === selectedDatasetId).map((comparison) => (
                      <option key={comparison.comparison_id} value={comparison.comparison_id}>{comparison.comparison_id}</option>
                    ))}
                  </select>
                </label>
                <label className="filterControl">
                  <span>Field</span>
                  <select value={selectedField} onChange={(event) => setSelectedField(event.target.value)}>
                    {(Array.isArray(selectedComparison?.available_fields) && selectedComparison.available_fields.length > 0 ? selectedComparison.available_fields : FIELD_PREFERENCE[selectedDatasetId] ?? ["density"]).map((field) => (
                      <option key={field} value={field}>{field}</option>
                    ))}
                  </select>
                </label>
                <label className="filterControl">
                  <span>Timestep</span>
                  <input type="range" min={0} max={Math.max(availableTimesteps.length - 1, 0)} value={Math.min(selectedTimestep, Math.max(availableTimesteps.length - 1, 0))} onChange={(event) => setSelectedTimestep(Number(event.target.value))} />
                </label>
                <label className="filterControl">
                  <span>Slice plane</span>
                  <select value={selectedSliceAxis} onChange={(event) => setSelectedSliceAxis(event.target.value)}>
                    <option value="xy">xy</option>
                    <option value="xz">xz</option>
                    <option value="yz">yz</option>
                  </select>
                </label>
                <label className="filterControl">
                  <span>Flow basis</span>
                  <select value={selectedVectorField} onChange={(event) => setSelectedVectorField(event.target.value)}>
                    {vectorFieldOptions.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
                  </select>
                </label>
                <label className="filterControl">
                  <span>Depth</span>
                  <input type="range" min={0} max={activeSliceDepthMax} value={Math.min(selectedSliceDepth, activeSliceDepthMax)} onChange={(event) => setSelectedSliceDepth(Number(event.target.value))} />
                </label>
                <div className="comparisonBadgeRow">
                  {(selectedComparison?.metric_family_badges ?? []).map((badge) => (
                    <StatusBadge key={badge.run_id}>{metricFamilyBadge(badge.metric_family)} · {badge.label}</StatusBadge>
                  ))}
                </div>
              </div>

              <div className="comparisonGrid">
                <article className="primaryPanel">
                  <p className="micro">Ground truth</p>
                  {firstGrid ? <ColorHeatmap grid={firstGrid} map="magma" label="Ground truth slice" /> : <UnavailablePanel title="Ground truth" note="No reference slice artifact was found for this field." />}
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Classical solver</p>
                  {classicalGrid ? <ColorHeatmap grid={classicalGrid} map="viridis" label="Classical prediction slice" /> : <ComparisonMetricPanel title="Classical prediction" run={selectedComparison?.classical_run} fieldMetrics={selectedComparison?.per_field_metrics?.[selectedField]} />}
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Physics NN</p>
                  {physicsGrid ? <ColorHeatmap grid={physicsGrid} map="plasma" label="Physics prediction slice" /> : <ComparisonMetricPanel title="Physics prediction" run={selectedComparison?.physics_nn_run} fieldMetrics={selectedComparison?.per_field_metrics?.[selectedField]} />}
                </article>
                <article className="warningPanel">
                  <p className="micro">Difference map</p>
                  {improvementGrid ? <ColorHeatmap grid={improvementGrid} map="coolwarm" label="Relative improvement slice" /> : (
                    <div className="comparisonMetricPanel">
                      <strong>What changed</strong>
                      <p className="mutedLine">
                        {typeof selectedComparison?.per_field_metrics?.[selectedField]?.improvement_pct === "number"
                          ? `${(selectedComparison.per_field_metrics?.[selectedField]?.improvement_pct as number) >= 0 ? "+" : ""}${formatNumber(selectedComparison.per_field_metrics?.[selectedField]?.improvement_pct as number, 1)}% hybrid improvement on ${selectedField.replaceAll("_", " ")}`
                          : "Per-pixel difference maps require aligned prediction tensor export."}
                      </p>
                      <p className="mutedLine">{selectedComparison?.failure_modes?.[0] ?? "Aligned comparison export pending"}</p>
                    </div>
                  )}
                </article>
              </div>

              <div className="comparisonGrid comparisonGridSecondary">
                <article className="secondaryPanel">
                  <p className="micro">Classical error</p>
                  {classicalErrorGrid ? <ColorHeatmap grid={classicalErrorGrid} map="magma" label="Classical error slice" /> : <ComparisonMetricPanel title="Classical error" run={selectedComparison?.classical_run} />}
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Physics error</p>
                  {physicsErrorGrid ? <ColorHeatmap grid={physicsErrorGrid} map="magma" label="Physics error slice" /> : <ComparisonMetricPanel title="Physics error" run={selectedComparison?.physics_nn_run} />}
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Relative improvement</p>
                  <FieldMetricBars metrics={selectedComparison?.per_field_metrics} />
                </article>
              </div>

              <div className="comparisonGrid">
                <article className="primaryPanel">
                  <p className="micro">Ground truth flow</p>
                  <FlowFieldScene payload={truthVectorPayload as Record<string, unknown> | null} title="Ground truth flow observatory" />
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Classical flow</p>
                  <FlowFieldScene payload={classicalVectorPayload as Record<string, unknown> | null} title="Classical flow observatory" />
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Physics NN flow</p>
                  <FlowFieldScene payload={hybridVectorPayload as Record<string, unknown> | null} title="Physics flow observatory" />
                </article>
                <article className="interactivePanel">
                  <p className="micro">Flow reading</p>
                  <div className="comparisonMetricPanel">
                    <strong>{selectedVectorField === "magnetic" ? "Magnetic topology" : "Velocity transport"}</strong>
                    <p className="mutedLine">These streamlines and glyphs are derived from the live in-plane tensor components, not from a placeholder image.</p>
                    <p className="mutedLine">Use plane, depth, and timestep to inspect where transport structure is preserved, destabilized, or corrected by the hybrid operator.</p>
                    <p className="mutedLine">{selectedSliceAxis.toUpperCase()} plane · depth {Math.min(selectedSliceDepth, activeSliceDepthMax)} · {selectedVectorField} basis.</p>
                  </div>
                </article>
              </div>

              <div className="physicsCardGrid">
                <article className="primaryPanel">
                  <p className="micro">Rollout degradation chart</p>
                  <RolloutChart notebookSeries={selectedComparison?.timeseries.notebook_series ?? []} anchors={selectedComparison?.timeseries.published_reference_anchors ?? []} />
                </article>
                <article className="interactivePanel">
                  <p className="micro">Metric intelligence</p>
                  <div className="attentionList">
                    <div className="attentionItem infoPanel">
                      <strong>Short horizon winner</strong>
                      <p>{String(selectedComparison?.winner_summary?.short_horizon_winner ?? selectedComparison?.diagnostics.short_horizon_winner ?? "Unavailable")}</p>
                    </div>
                    <div className="attentionItem infoPanel">
                      <strong>Long horizon winner</strong>
                      <p>{String(selectedComparison?.winner_summary?.long_horizon_winner ?? selectedComparison?.diagnostics.long_horizon_winner ?? "Unavailable")}</p>
                    </div>
                    <div className="attentionItem warningPanel">
                      <strong>Failure mode</strong>
                      <p>{Array.isArray(selectedComparison?.failure_modes) ? String(selectedComparison?.failure_modes[0] ?? "Unavailable") : Array.isArray(selectedComparison?.diagnostics.failure_modes) ? String(selectedComparison?.diagnostics.failure_modes[0] ?? "Unavailable") : "Unavailable"}</p>
                    </div>
                    <div className="attentionItem secondaryPanel">
                      <strong>Verdict</strong>
                      <p>{formatVerdictLine(whatMatters.didPhysicsBeatClassical === true ? `Physics-NN currently beats classical on ${selectedField.replaceAll("_", " ")}.` : whatMatters.didPhysicsBeatClassical === false ? `Classical currently beats Physics-NN on ${selectedField.replaceAll("_", " ")}.` : "", "Insufficient aligned prediction artifacts for a direct slice verdict.")}</p>
                    </div>
                    <div className="attentionItem secondaryPanel">
                      <strong>What to run next</strong>
                      <p>{whatMatters.whatToRunNext}</p>
                    </div>
                  </div>
                </article>
              </div>
              {!directComparisonAvailable ? <p className="warningText">Direct slice comparison is unavailable for the current selection. Use runs with aligned prediction exports, or rerun the approved export path for this dataset/model pair.</p> : null}
            </div>
          ) : null}

          {room === "visualization" ? (
            <div className="physicsRoomStack">
              <div className="comparisonToolbar">
                <label className="filterControl">
                  <span>Run</span>
                  <select value={selectedRun?.manifest.run_id ?? selectedRunId} onChange={(event) => setSelectedRunId(event.target.value)}>
                    {runs.map((run) => <option key={run.run_id} value={run.run_id}>{run.experiment_id} · {run.run_id.slice(0, 8)}</option>)}
                  </select>
                </label>
                <label className="filterControl">
                  <span>Field</span>
                  <select value={selectedField} onChange={(event) => setSelectedField(event.target.value)}>
                    {(FIELD_PREFERENCE[selectedRun?.manifest.dataset_id ?? selectedDatasetId] ?? ["density"]).map((field) => <option key={field} value={field}>{field}</option>)}
                  </select>
                </label>
                <label className="filterControl">
                  <span>Timestep</span>
                  <input type="range" min={0} max={Math.max(availableTimesteps.length - 1, 0)} value={Math.min(selectedTimestep, Math.max(availableTimesteps.length - 1, 0))} onChange={(event) => setSelectedTimestep(Number(event.target.value))} />
                </label>
                <label className="filterControl">
                  <span>Slice plane</span>
                  <select value={selectedSliceAxis} onChange={(event) => setSelectedSliceAxis(event.target.value)}>
                    <option value="xy">xy</option>
                    <option value="xz">xz</option>
                    <option value="yz">yz</option>
                  </select>
                </label>
                <label className="filterControl">
                  <span>Flow basis</span>
                  <select value={selectedVectorField} onChange={(event) => setSelectedVectorField(event.target.value)}>
                    {vectorFieldOptions.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
                  </select>
                </label>
                <label className="filterControl">
                  <span>Depth</span>
                  <input type="range" min={0} max={activeSliceDepthMax} value={Math.min(selectedSliceDepth, activeSliceDepthMax)} onChange={(event) => setSelectedSliceDepth(Number(event.target.value))} />
                </label>
                <div className="timelineControls">
                  <ActionButton type="button" tone="secondary" className="subtleButton" onClick={() => setIsTimelinePlaying((value) => !value)}>
                    {isTimelinePlaying ? "Pause" : "Play"}
                  </ActionButton>
                  <label className="filterControl compactFilterControl">
                    <span>Speed</span>
                    <select value={String(playbackSpeedMs)} onChange={(event) => setPlaybackSpeedMs(Number(event.target.value))}>
                      <option value="1000">1.0x</option>
                      <option value="700">1.5x</option>
                      <option value="450">2.0x</option>
                    </select>
                  </label>
                </div>
                <StatusBadge>View mode: particles</StatusBadge>
                <StatusBadge>Comparison mode: truthful artifact-only</StatusBadge>
                <StatusBadge>{selectedSliceAxis.toUpperCase()} plane · depth {Math.min(selectedSliceDepth, activeSliceDepthMax)}</StatusBadge>
                <ActionButton type="button" tone="secondary" className="subtleButton" onClick={() => setCameraResetNonce((value) => value + 1)}>Reset camera</ActionButton>
                <ActionButton type="button" tone="secondary" className="subtleButton" onClick={() => setCameraResetNonce((value) => value + 1)}>Fit to view</ActionButton>
              </div>

              <div className="comparisonGrid">
                <article className="primaryPanel">
                  <p className="micro">Ground truth slice</p>
                  {observatoryGrid(tensorGroundTruthPayload) ? <ColorHeatmap grid={observatoryGrid(tensorGroundTruthPayload)!} map="magma" label="Ground truth observatory slice" /> : observatoryGrid(observatoryGroundTruthPayload) ? <ColorHeatmap grid={observatoryGrid(observatoryGroundTruthPayload)!} map="magma" label="Ground truth observatory slice" /> : <UnavailablePanel title="Ground truth slice" note="No observatory slice payload exists for this field." />}
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Classical slice</p>
                  {observatoryGrid(tensorClassicalPayload) ? <ColorHeatmap grid={observatoryGrid(tensorClassicalPayload)!} map="viridis" label="Classical observatory slice" /> : observatoryGrid(observatoryClassicalPayload) ? <ColorHeatmap grid={observatoryGrid(observatoryClassicalPayload)!} map="viridis" label="Classical observatory slice" /> : <UnavailablePanel title="Classical slice" note="No classical observatory slice exists for this field." />}
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Physics NN slice</p>
                  {observatoryGrid(tensorHybridPayload) ? <ColorHeatmap grid={observatoryGrid(tensorHybridPayload)!} map="plasma" label="Physics slice" /> : observatoryGrid(observatoryHybridPayload) ? <ColorHeatmap grid={observatoryGrid(observatoryHybridPayload)!} map="plasma" label="Physics slice" /> : <UnavailablePanel title="Physics slice" note="No Physics-NN observatory slice exists for this field." />}
                </article>
                <article className="warningPanel">
                  <p className="micro">Correction / improvement</p>
                  {observatoryGrid(tensorImprovementPayload) ? <ColorHeatmap grid={observatoryGrid(tensorImprovementPayload)!} map="coolwarm" label="Improvement slice" /> : observatoryGrid(tensorCorrectionPayload) ? <ColorHeatmap grid={observatoryGrid(tensorCorrectionPayload)!} map="coolwarm" label="Correction slice" /> : observatoryGrid(observatoryImprovementPayload) ? <ColorHeatmap grid={observatoryGrid(observatoryImprovementPayload)!} map="coolwarm" label="Improvement slice" /> : observatoryGrid(observatoryCorrectionPayload) ? <ColorHeatmap grid={observatoryGrid(observatoryCorrectionPayload)!} map="coolwarm" label="Correction slice" /> : <UnavailablePanel title="Correction" note="No correction or improvement slice was exported for this field." />}
                </article>
              </div>

              <div className="comparisonGrid comparisonGridSecondary">
                <article className="secondaryPanel">
                  <p className="micro">Classical error</p>
                  {observatoryGrid(tensorClassicalErrorPayload) ? <ColorHeatmap grid={observatoryGrid(tensorClassicalErrorPayload)!} map="magma" label="Classical error slice" /> : observatoryGrid(observatoryClassicalErrorPayload) ? <ColorHeatmap grid={observatoryGrid(observatoryClassicalErrorPayload)!} map="magma" label="Classical error slice" /> : <UnavailablePanel title="Classical error" note="No classical error slice is linked for this field." />}
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Physics error</p>
                  {observatoryGrid(tensorHybridErrorPayload) ? <ColorHeatmap grid={observatoryGrid(tensorHybridErrorPayload)!} map="magma" label="Physics error slice" /> : observatoryGrid(observatoryHybridErrorPayload) ? <ColorHeatmap grid={observatoryGrid(observatoryHybridErrorPayload)!} map="magma" label="Physics error slice" /> : <UnavailablePanel title="Physics error" note="No Physics-NN error slice is linked for this field." />}
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Research verdict</p>
                  <div className="comparisonMetricPanel">
                    <strong>{String(observatoryVerdictPayload?.best_model ?? "Unavailable").replaceAll("_", " ")}</strong>
                    <p className="mutedLine">Best field: {String(observatoryVerdictPayload?.best_field ?? "Unavailable")}</p>
                    <p className="mutedLine">Weakest field: {String(observatoryVerdictPayload?.weakest_field ?? "Unavailable")}</p>
                    <p className="mutedLine">{String(observatoryVerdictPayload?.recommendation ?? "No observatory verdict is linked to this run yet.")}</p>
                  </div>
                </article>
              </div>

              <div className="comparisonGrid">
                <article className="primaryPanel">
                  <p className="micro">Ground truth flow</p>
                  <FlowFieldScene payload={truthVectorPayload as Record<string, unknown> | null} title="Ground truth flow scene" />
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Classical flow</p>
                  <FlowFieldScene payload={classicalVectorPayload as Record<string, unknown> | null} title="Classical flow scene" />
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Physics NN flow</p>
                  <FlowFieldScene payload={hybridVectorPayload as Record<string, unknown> | null} title="Physics flow scene" />
                </article>
                <article className="interactivePanel">
                  <p className="micro">Flow basis</p>
                  <div className="comparisonMetricPanel">
                    <strong>{selectedVectorField === "magnetic" ? "MHD magnetic structure" : "Transport field structure"}</strong>
                    <p className="mutedLine">This scene is computed directly from the selected tensor slice, then rendered as streamlines and directional glyphs.</p>
                    <p className="mutedLine">Switch flow basis, plane, depth, and timestep to inspect topology drift and correction behavior.</p>
                  </div>
                </article>
              </div>

              <div className="comparisonGrid">
                <article className="primaryPanel volumePanel">
                  <p className="micro">Ground truth volume</p>
                  <div className="visualizationFrame">
                    {visibleArtifactPayload ? <VolumeScene payload={visibleArtifactPayload} timestep={selectedTimestep} sceneKey={`${selectedRunId}-${selectedField}-${selectedTimestep}-${cameraResetNonce}`} /> : <UnavailablePanel title="Volume viewer" note="No sparse volume artifact exists for this field." />}
                  </div>
                </article>
                <article className="secondaryPanel volumePanel">
                  <p className="micro">Classical</p>
                  <ComparisonMetricPanel title="Classical volume" run={selectedComparison?.classical_run ?? selectedRun?.manifest} />
                </article>
                <article className="secondaryPanel volumePanel">
                  <p className="micro">Physics NN</p>
                  <ComparisonMetricPanel title="Physics volume" run={selectedComparison?.physics_nn_run ?? selectedRun?.manifest} />
                </article>
                <article className="warningPanel volumePanel">
                  <p className="micro">Difference overlay</p>
                  <div className="comparisonMetricPanel">
                    <strong>Viewer status</strong>
                    <p className="mutedLine">Ground-truth sparse 3D artifacts are available.</p>
                    <p className="mutedLine">Prediction overlays require aligned prediction exports for the selected run; the GPU export path now produces those bundles when available.</p>
                    <p className="mutedLine">Camera reset and bounded zoom are enabled to avoid unusable auto-zoom states.</p>
                  </div>
                </article>
              </div>

              <div className="physicsCardGrid">
                <article className="primaryPanel">
                  <p className="micro">Rollout trajectory</p>
                  {payloadAvailable(observatoryRolloutPayload) ? <RolloutDynamics payload={observatoryRolloutPayload as Record<string, unknown>} /> : <UnavailablePanel title="Rollout trajectory" note="No observatory rollout trajectory is linked for this run." />}
                </article>
                <article className="interactivePanel">
                  <p className="micro">Diagnostics observatory</p>
                  <div className="attentionList">
                    <div className="attentionItem infoPanel">
                      <strong>Divergence</strong>
                      <p>{payloadAvailable(observatoryDivergencePayload) ? String((observatoryDivergencePayload as Record<string, unknown>).kind ?? "available").replaceAll("_", " ") : "Unavailable"}</p>
                    </div>
                    <div className="attentionItem infoPanel">
                      <strong>Vorticity</strong>
                      <p>{payloadAvailable(observatoryVorticityPayload) ? String((observatoryVorticityPayload as Record<string, unknown>).kind ?? "available").replaceAll("_", " ") : "Unavailable"}</p>
                    </div>
                    <div className="attentionItem secondaryPanel">
                      <strong>Conservation</strong>
                      <p>{payloadAvailable(observatoryConservationPayload) ? "Mean-drift rows exported." : "Unavailable"}</p>
                    </div>
                    <div className="attentionItem warningPanel">
                      <strong>Energy spectrum</strong>
                      <p>{payloadAvailable(observatorySpectrumPayload) ? "FFT radial energy proxy exported." : "Unavailable"}</p>
                    </div>
                    <div className="attentionItem secondaryPanel">
                      <strong>Rollout horizons</strong>
                      <p>{Object.entries((observatoryRolloutMetricsPayload as Record<string, unknown> | null)?.horizons ?? {}).slice(0, 4).map(([horizon, value]) => `${horizon}: ${typeof (value as { rel_error?: number | null }).rel_error === "number" ? formatNumber((value as { rel_error?: number }).rel_error as number, 3) : "n/a"}`).join(" · ") || "Unavailable"}</p>
                    </div>
                  </div>
                </article>
              </div>

              <div className="comparisonGrid">
                <article className="primaryPanel">
                  <p className="micro">Vorticity structure</p>
                  {payloadAvailable(observatoryVorticityPayload) ? <DiagnosticSliceTriptych payload={observatoryVorticityPayload as Record<string, unknown>} title="Vorticity" /> : <UnavailablePanel title="Vorticity" note="No vorticity proxy is linked for this run." />}
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Divergence structure</p>
                  {payloadAvailable(observatoryDivergencePayload) ? <DiagnosticSliceTriptych payload={observatoryDivergencePayload as Record<string, unknown>} title="Divergence" /> : <UnavailablePanel title="Divergence" note="No divergence proxy is linked for this run." />}
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Energy spectrum</p>
                  {payloadAvailable(observatorySpectrumPayload) ? <SpectrumChart payload={observatorySpectrumPayload as Record<string, unknown>} /> : <UnavailablePanel title="Energy spectrum" note="No energy spectrum payload is linked for this run." />}
                </article>
              </div>

              <div className="physicsCardGrid">
                <article className="secondaryPanel">
                  <p className="micro">Topology / attractor proxy</p>
                  {payloadAvailable(observatoryTopologyAttractors) ? <ProjectionPlot payload={observatoryTopologyAttractors as Record<string, unknown>} title="Attractor trajectory proxy" /> : <UnavailablePanel title="Attractor proxy" note="No topology attractor payload is linked for this run." />}
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Phase-space proxy</p>
                  <div className="comparisonMetricPanel">
                    <strong>Connected regions</strong>
                    <p className="mutedLine">Truth {String(observatoryTopologyPhase?.ground_truth_components ?? "n/a")} · Classical {String(observatoryTopologyPhase?.classical_components ?? "n/a")} · Hybrid {String(observatoryTopologyPhase?.hybrid_components ?? "n/a")}</p>
                    <p className="mutedLine">{String((Array.isArray(observatoryTopologyPhase?.notes) ? observatoryTopologyPhase?.notes[0] : null) ?? "No phase-space topology proxy was exported.")}</p>
                  </div>
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Persistence proxy</p>
                  <div className="comparisonMetricList">
                    {Array.isArray(observatoryTopologyPersistence?.bars) ? (observatoryTopologyPersistence?.bars as Array<Record<string, unknown>>).map((bar, index) => (
                      <small key={`${String(bar.series ?? index)}`}>{String(bar.series ?? "series")}: death {typeof bar.death === "number" ? formatNumber(bar.death as number, 3) : "n/a"}</small>
                    )) : <small>No persistence proxy payload is linked for this run.</small>}
                  </div>
                </article>
              </div>
            </div>
          ) : null}

          {room === "architecture" ? (
            <div className="physicsRoomStack">
              <div className="architectureWorkbenchHeader">
                <label className="filterControl">
                  <span>Dataset</span>
                  <select value={selectedDatasetId} onChange={(event) => {
                    const nextDatasetId = event.target.value;
                    setSelectedDatasetId(nextDatasetId);
                    setSelectedVectorField(nextDatasetId === "MHD_64" ? "magnetic" : "velocity");
                    setSelectedField(FIELD_PREFERENCE[nextDatasetId]?.[0] ?? "density");
                  }}>
                    {datasetOptions.map((datasetId) => <option key={datasetId} value={datasetId}>{datasetId}</option>)}
                  </select>
                </label>
                <label className="filterControl">
                  <span>Operator</span>
                  <select value={selectedArchitecture?.model_id ?? ""} onChange={(event) => setSelectedArchitectureId(event.target.value)}>
                    {architectureChoices.map((architecture) => (
                      <option key={architecture.model_id} value={architecture.model_id}>{architecture.title}</option>
                    ))}
                  </select>
                </label>
                <div className="comparisonBadgeRow">
                  <StatusBadge>{resolvedArchitecture?.reference_only ? "Reference operator" : "Replay-backed operator"}</StatusBadge>
                  <StatusBadge>{resolvedArchitecture?.dataset ?? selectedDatasetId}</StatusBadge>
                  <StatusBadge>{activeArchitectureStateBundle ? "Operator trace live" : "Operator trace absent"}</StatusBadge>
                </div>
              </div>

              <div className="roomTabs architectureSectionTabs">
                {ARCHITECTURE_SECTIONS.map((section) => (
                  <button
                    key={section.id}
                    type="button"
                    className={architectureSection === section.id ? "roomTab activeRoomTab" : "roomTab"}
                    onClick={() => setArchitectureSection(section.id)}
                  >
                    {architectureSection === section.id ? <motion.span layoutId="physics-architecture-section" className="tabIndicatorGlow" aria-hidden="true" /> : null}
                    {section.label}
                  </button>
                ))}
              </div>

              {!resolvedArchitecture ? (
                <article className="secondaryPanel">
                  <p className="micro">Architecture metadata</p>
                  <p className="mutedLine">No model architecture metadata has been exported yet.</p>
                </article>
              ) : null}

              {resolvedArchitecture && architectureSection === "overview" ? (
                <div className="physicsRoomStack">
                  <div className="metricGrid architectureMetricGrid">
                    <ArchitectureInlineMetric label="Operator" value={resolvedArchitecture.title} note={resolvedArchitecture.source ?? "local architecture summary"} />
                    <ArchitectureInlineMetric label="Parameters" value={typeof resolvedArchitecture.parameter_count === "number" ? resolvedArchitecture.parameter_count.toLocaleString() : "unavailable"} note={resolvedArchitecture.reference_only ? "reference-only model" : "checkpoint-derived metadata"} />
                    <ArchitectureInlineMetric label="Input fields" value={String(resolvedArchitecture.input_fields?.length ?? 0)} note={(resolvedArchitecture.input_fields ?? []).join(", ")} />
                    <ArchitectureInlineMetric label="Output fields" value={String(resolvedArchitecture.output_fields?.length ?? 0)} note={(resolvedArchitecture.output_fields ?? []).join(", ")} />
                  </div>
                  <div className="physicsCardGrid architectureGrid">
                    <ArchitecturePanel architecture={resolvedArchitecture} />
                    <article className="interactivePanel">
                      <p className="micro">Operator verdict</p>
                      <div className="attentionList">
                        <div className="attentionItem infoPanel">
                          <strong>Current winner</strong>
                          <p>{String(selectedComparison?.winner_summary?.short_horizon_winner ?? "Unavailable")}</p>
                        </div>
                        <div className="attentionItem warningPanel">
                          <strong>Dominant failure</strong>
                          <p>{String(selectedComparison?.failure_modes?.[0] ?? resolvedArchitecture.failure_hypotheses?.[0] ?? "Unavailable")}</p>
                        </div>
                        <div className="attentionItem secondaryPanel">
                          <strong>Interpretability status</strong>
                          <p>{resolvedArchitecture.reference_only ? "Reference architecture summary only; this model is not running with local trace replay." : activeArchitectureStateBundle ? "Temporal operator replay is loaded, so flow, activation, latent, and constraint views can follow the real checkpoint trace." : "This operator is selected without a local replay trace, so only structural views are visible."}</p>
                        </div>
                      </div>
                    </article>
                  </div>
                </div>
              ) : null}

              {resolvedArchitecture && architectureSection === "operator_flow" ? (
                <div className="physicsRoomStack">
                  <article className="primaryPanel">
                    <p className="micro">Model as physical operator</p>
                    <NeuralArchitectureCinema payload={activeArchitectureGraphPayload} truthPayload={activeArchitectureTruthPayload} />
                  </article>
                  <div className="physicsCardGrid architectureGrid">
                    <article className="secondaryPanel">
                      <p className="micro">Correction path</p>
                      <h3>{String(resolvedArchitecture.correction_path?.type ?? "Unavailable").replaceAll("_", " ")}</h3>
                      <p className="mutedLine">{String(resolvedArchitecture.correction_path?.description ?? "No correction-path metadata exported.")}</p>
                    </article>
                    <article className="secondaryPanel">
                      <p className="micro">Physics entry points</p>
                      <div className="attentionList">
                        {(resolvedArchitecture.physics_constraints ?? []).length > 0 ? (resolvedArchitecture.physics_constraints ?? []).map((constraint, index) => (
                          <div key={`${String(constraint.name ?? index)}`} className="attentionItem infoPanel">
                            <strong>{String(constraint.name ?? "constraint")}</strong>
                            <p>{String(constraint.entry_point ?? "entry point")} · {String(constraint.effect ?? "effect unavailable")}</p>
                          </div>
                        )) : <p className="mutedLine">No explicit physics entry points are exported for this operator.</p>}
                      </div>
                    </article>
                    <article className="interactivePanel">
                      <p className="micro">Classical vs selected operator</p>
                      <div className="operatorComparisonGrid">
                        <div>
                          <strong>{datasetClassicalArchitecture?.title ?? "Classical baseline"}</strong>
                          <ArchitectureFlow items={Array.isArray(datasetClassicalArchitecture?.operator_flow) ? datasetClassicalArchitecture?.operator_flow as Array<Record<string, unknown>> : []} />
                        </div>
                        <div>
                          <strong>{resolvedArchitecture.title}</strong>
                          <ArchitectureFlow items={Array.isArray(resolvedArchitecture.operator_flow) ? resolvedArchitecture.operator_flow : []} />
                        </div>
                      </div>
                    </article>
                    <article className="secondaryPanel">
                      <p className="micro">Signal interpretation</p>
                      <div className="comparisonMetricList">
                        {(Array.isArray(resolvedArchitecture.physics_loss_connections) ? resolvedArchitecture.physics_loss_connections : []).map((item) => (
                          <small key={String(item)}>{String(item).replaceAll("_", " ")}</small>
                        ))}
                        {Array.isArray(resolvedArchitecture.physics_loss_connections) && resolvedArchitecture.physics_loss_connections.length === 0 ? <small>No explicit physics-loss edge list was exported for this operator.</small> : null}
                      </div>
                    </article>
                  </div>
                </div>
              ) : null}

              {resolvedArchitecture && architectureSection === "activations" ? (
                <div className="physicsRoomStack">
                  <article className="primaryPanel">
                    <p className="micro">Activation cinema</p>
                    {architectureTimelinePayload ? (
                      <div className="physicsRoomStack">
                        <div className="timelineControls">
                          <ActionButton type="button" tone="secondary" className="subtleButton" onClick={() => setIsTimelinePlaying((value) => !value)}>
                            {isTimelinePlaying ? "Pause cinema" : "Play cinema"}
                          </ActionButton>
                          <label className="filterControl compactFilterControl">
                            <span>Step</span>
                            <input type="range" min={0} max={Math.max(architectureFrameCount - 1, 0)} value={architectureStep} onChange={(event) => setSelectedTimestep(Number(event.target.value))} />
                          </label>
                        </div>
                        <ActivationCinema payload={architectureTimelinePayload} step={architectureStep} />
                      </div>
                    ) : <ArchitectureUnavailable title="Activation cinema" note="No timestep-resolved activation frames were exported for this operator replay." />}
                  </article>
                  <div className="physicsCardGrid architectureGrid">
                    <article className="primaryPanel">
                      <p className="micro">Encoder activations</p>
                      {payloadAvailable(observatoryActivationEncoder) ? <ActivationAtlas payload={observatoryActivationEncoder as Record<string, unknown>} /> : <ArchitectureUnavailable title="Encoder activations" note="No encoder activation payload was exported for this run." />}
                    </article>
                    <article className="secondaryPanel">
                      <p className="micro">Latent activations</p>
                      {payloadAvailable(observatoryActivationLatent) ? <ActivationAtlas payload={observatoryActivationLatent as Record<string, unknown>} /> : <ArchitectureUnavailable title="Latent activations" note="No latent activation payload was exported for this run." />}
                    </article>
                    <article className="secondaryPanel">
                      <p className="micro">Decoder / correction</p>
                      {payloadAvailable(observatoryActivationDecoder) || payloadAvailable(observatoryActivationCorrection) ? (
                        <div className="physicsRoomStack">
                          {payloadAvailable(observatoryActivationDecoder) ? <ActivationAtlas payload={observatoryActivationDecoder as Record<string, unknown>} /> : null}
                          {payloadAvailable(observatoryActivationCorrection) ? <ActivationAtlas payload={observatoryActivationCorrection as Record<string, unknown>} /> : null}
                        </div>
                      ) : <ArchitectureUnavailable title="Decoder activations" note="No decoder or correction activation payload was exported for this run." />}
                    </article>
                  </div>
                  <article className="secondaryPanel">
                    <p className="micro">Activation atlas</p>
                    {payloadAvailable(activationIndexPayload) ? (
                      <ActivationAtlas payload={activationIndexPayload as Record<string, unknown>} />
                    ) : (
                      <>
                        <p className="mutedLine">{String(activationIndexPayload?.reason ?? "No intermediate activations were exported for this operator replay.")}</p>
                        {Array.isArray(activationIndexPayload?.expected_layers) ? (
                          <div className="comparisonMetricList">
                            {(activationIndexPayload?.expected_layers as Array<Record<string, unknown>>).slice(0, 8).map((layer) => (
                              <small key={String(layer.id ?? layer.label ?? "layer")}>{String(layer.label ?? layer.id ?? "layer")}</small>
                            ))}
                          </div>
                        ) : null}
                      </>
                    )}
                  </article>
                </div>
              ) : null}

              {resolvedArchitecture && architectureSection === "latent_geometry" ? (
                <div className="physicsCardGrid architectureGrid">
                  <article className="primaryPanel">
                    <p className="micro">Latent geometry</p>
                    <h3>{String(resolvedArchitecture.latent_geometry?.representation ?? "Unavailable")}</h3>
                    <p className="mutedLine">
                      {resolvedArchitecture.latent_geometry?.available === true
                        ? "Latent projections are loaded into the observatory for direct trajectory inspection."
                        : String(resolvedArchitecture.latent_geometry?.reason ?? "Latent geometry replay is not available for this operator.")}
                    </p>
                  </article>
                  {payloadAvailable(latentProjectionPayload) ? (
                    <article className="primaryPanel">
                      <p className="micro">Metric-space projection</p>
                      <ProjectionPlot payload={latentProjectionPayload as Record<string, unknown>} title="Operator metric-space projection" />
                    </article>
                  ) : (
                    <ArchitectureUnavailable title="Trajectory projection" note="Latent trajectory projection was not exported for the current operator replay." />
                  )}
                  {payloadAvailable(phaseSpaceProxyPayload) ? (
                    <article className="secondaryPanel">
                      <p className="micro">Phase-space proxy</p>
                      <div className="detailList compactDetailList">
                        {Array.isArray((phaseSpaceProxyPayload as Record<string, unknown>).points) ? ((phaseSpaceProxyPayload as Record<string, unknown>).points as Array<Record<string, unknown>>).map((point) => (
                          <div key={String(point.series ?? point.label ?? "point")}>
                            <dt>{String(point.label ?? point.series ?? "point")}</dt>
                            <dd>{Object.entries((point.values as Record<string, unknown>) ?? {}).slice(0, 3).map(([key, value]) => `${key}: ${typeof value === "number" ? formatNumber(value as number, 3) : "n/a"}`).join(" · ")}</dd>
                          </div>
                        )) : null}
                      </div>
                    </article>
                  ) : (
                    <ArchitectureUnavailable title="Error manifold" note={String(hiddenRolloutPayload?.reason ?? "No latent/error manifold projection was exported for this operator.")} />
                  )}
                  <article className="secondaryPanel">
                    <p className="micro">Latent evolution cinema</p>
                    {architectureTimelinePayload ? <LatentStageCinema payload={architectureTimelinePayload} step={architectureStep} /> : <ArchitectureUnavailable title="Latent evolution" note="No timestep-resolved latent stages were exported for this operator." />}
                  </article>
                  <article className="secondaryPanel">
                    <p className="micro">Operator topology</p>
                    <ArchitectureGraphView payload={activeArchitectureGraphPayload} mode="topology" />
                  </article>
                </div>
              ) : null}

              {resolvedArchitecture && architectureSection === "correction_dynamics" ? (
                <div className="physicsCardGrid architectureGrid">
                  <article className="primaryPanel">
                    <p className="micro">Neural correction contribution</p>
                    <h3>{String(resolvedArchitecture.correction_path?.type ?? "Unavailable").replaceAll("_", " ")}</h3>
                    <p className="mutedLine">{String(resolvedArchitecture.correction_path?.description ?? "No correction-path metadata exported.")}</p>
                  </article>
                  <article className="interactivePanel">
                    <p className="micro">Correction field summary</p>
                    {payloadAvailable(correctionSummaryPayload) ? (
                      <CorrectionSummary payload={correctionSummaryPayload as Record<string, unknown>} />
                    ) : (
                      <p className="mutedLine">No aligned correction export is available for this operator.</p>
                    )}
                  </article>
                </div>
              ) : null}

              {resolvedArchitecture && architectureSection === "physics_constraints" ? (
                <div className="physicsCardGrid architectureGrid">
                  {(resolvedArchitecture.physics_constraints ?? []).length > 0 ? (resolvedArchitecture.physics_constraints ?? []).map((constraint, index) => (
                    <article key={`${String(constraint.name ?? index)}`} className="primaryPanel">
                      <p className="micro">{String(constraint.status ?? "constraint").toUpperCase()}</p>
                      <h3>{String(constraint.name ?? "constraint")}</h3>
                      <p className="mutedLine">Entry: {String(constraint.entry_point ?? "Unavailable")}</p>
                      <p className="mutedLine">Effect: {String(constraint.effect ?? "Unavailable")}</p>
                    </article>
                  )) : <ArchitectureUnavailable title="Physics constraints" note="This operator has no explicit exported physics-constraint pathway metadata." />}
                  <article className="interactivePanel">
                    <p className="micro">Physics penalty observatory</p>
                    {payloadAvailable(constraintSummaryPayload) ? (
                      <div className="physicsRoomStack">
                        <ConstraintObservatory payload={constraintSummaryPayload as Record<string, unknown>} />
                        {architectureTimelinePayload ? <ConstraintFrameCinema payload={architectureTimelinePayload} step={architectureStep} /> : null}
                      </div>
                    ) : (
                      <p className="mutedLine">{String(constraintSummaryPayload?.reason ?? "Per-timestep penalty traces are unavailable; only operator-level constraint metadata is present.")}</p>
                    )}
                  </article>
                </div>
              ) : null}

              {resolvedArchitecture && architectureSection === "failure_modes" ? (
                <div className="physicsCardGrid architectureGrid">
                  <article className="warningPanel">
                    <p className="micro">Failure hypotheses</p>
                    <div className="attentionList">
                      {(resolvedArchitecture.failure_hypotheses ?? []).length > 0 ? (resolvedArchitecture.failure_hypotheses ?? []).map((item) => (
                        <div key={item} className="attentionItem warningPanel">
                          <strong>Failure path</strong>
                          <p>{item}</p>
                        </div>
                      )) : <p className="mutedLine">No architecture-specific failure hypotheses were exported.</p>}
                    </div>
                  </article>
                  <article className="secondaryPanel">
                    <p className="micro">Observed comparison failures</p>
                    <div className="attentionList">
                      {Array.isArray(selectedComparison?.failure_modes) && selectedComparison.failure_modes.length > 0 ? selectedComparison.failure_modes.map((item) => (
                        <div key={item} className="attentionItem infoPanel">
                          <strong>Observed</strong>
                          <p>{item}</p>
                        </div>
                      )) : <p className="mutedLine">No comparison-linked failure mode is available for the selected dataset.</p>}
                    </div>
                  </article>
                  <article className="secondaryPanel">
                    <p className="micro">Failure mode lab</p>
                    {payloadAvailable(failureSummaryPayload) || failureSummaryPayload ? (
                      <>
                        <p className="mutedLine">Best field: {String(failureSummaryPayload?.best_field ?? "Unavailable")}</p>
                        <p className="mutedLine">Worst field: {String(failureSummaryPayload?.worst_field ?? "Unavailable")}</p>
                        <p className="mutedLine">Trustworthiness: {String(failureSummaryPayload?.trustworthiness ?? "guarded")}</p>
                      </>
                    ) : <p className="mutedLine">No failure summary payload exists for this operator.</p>}
                  </article>
                </div>
              ) : null}

              {resolvedArchitecture && architectureSection === "rollout_dynamics" ? (
                <div className="physicsCardGrid architectureGrid">
                  <article className="primaryPanel">
                    <p className="micro">Rollout observatory</p>
                    {payloadAvailable(hiddenRolloutPayload) ? (
                      <RolloutDynamics payload={hiddenRolloutPayload as Record<string, unknown>} />
                    ) : payloadAvailable(observatoryRolloutPayload) ? (
                      <RolloutDynamics payload={observatoryRolloutPayload as Record<string, unknown>} />
                    ) : (
                      <p className="mutedLine">No rollout trajectory replay is available for this operator.</p>
                    )}
                  </article>
                  <article className="secondaryPanel">
                    <p className="micro">Interpretation</p>
                    <p className="mutedLine">
                      The rollout trajectory shows when autoregressive replay on the cached notebook sample begins to drift from truth. Use it to inspect instability onset, not to make full-dataset benchmark claims.
                    </p>
                  </article>
                  <article className="interactivePanel">
                    <p className="micro">Rollout control room</p>
                    <div className="timelineControls">
                      <ActionButton type="button" tone="secondary" className="subtleButton" onClick={() => setIsTimelinePlaying((value) => !value)}>
                        {isTimelinePlaying ? "Pause rollout" : "Play rollout"}
                      </ActionButton>
                      <label className="filterControl compactFilterControl">
                        <span>Speed</span>
                        <select value={String(playbackSpeedMs)} onChange={(event) => setPlaybackSpeedMs(Number(event.target.value))}>
                          <option value="1000">1.0x</option>
                          <option value="700">1.5x</option>
                          <option value="450">2.0x</option>
                        </select>
                      </label>
                    </div>
                    <p className="mutedLine">Current timestep {selectedTimestep} of {Math.max(availableTimesteps.length - 1, 0)}.</p>
                  </article>
                </div>
              ) : null}

              {resolvedArchitecture && architectureSection === "topology" ? (
                <div className="physicsRoomStack">
                  <article className="primaryPanel">
                    <p className="micro">Operator graph topology</p>
                    <ArchitectureGraphView payload={activeArchitectureGraphPayload} mode="topology" />
                  </article>
                  <div className="physicsCardGrid architectureGrid">
                  <article className="primaryPanel">
                    <p className="micro">Attractor topology proxy</p>
                    {payloadAvailable(observatoryTopologyAttractors) ? (
                      <ProjectionPlot payload={observatoryTopologyAttractors as Record<string, unknown>} title="Topology attractor proxy" />
                    ) : (
                      <p className="mutedLine">No attractor-topology payload is available for this run.</p>
                    )}
                  </article>
                  <article className="secondaryPanel">
                    <p className="micro">Connected-region preservation</p>
                    <p className="mutedLine">Truth {String(observatoryTopologyPhase?.ground_truth_components ?? "n/a")} · Classical {String(observatoryTopologyPhase?.classical_components ?? "n/a")} · Hybrid {String(observatoryTopologyPhase?.hybrid_components ?? "n/a")}</p>
                    <p className="mutedLine">{String((Array.isArray(observatoryTopologyPhase?.notes) ? observatoryTopologyPhase?.notes[0] : null) ?? "No connected-region topology proxy was exported.")}</p>
                  </article>
                  <article className="secondaryPanel">
                    <p className="micro">Persistence proxy</p>
                    <div className="comparisonMetricList">
                      {Array.isArray(observatoryTopologyPersistence?.bars) ? (observatoryTopologyPersistence?.bars as Array<Record<string, unknown>>).map((bar, index) => (
                        <small key={`${String(bar.series ?? index)}`}>{String(bar.series ?? "series")} death {typeof bar.death === "number" ? formatNumber(bar.death as number, 3) : "n/a"}</small>
                      )) : <small>No persistence proxy payload is available for this operator.</small>}
                    </div>
                  </article>
                  </div>
                </div>
              ) : null}

              {resolvedArchitecture && architectureSection === "comparison" ? (
                <div className="physicsRoomStack">
                  <div className="physicsCardGrid architectureGrid">
                    <article className="primaryPanel">
                      <p className="micro">Operator comparison</p>
                      <h3>{String(selectedComparison?.winner_summary?.short_horizon_winner ?? "Unavailable")}</h3>
                      <p className="mutedLine">Long horizon: {String(selectedComparison?.winner_summary?.long_horizon_winner ?? "Unavailable")}</p>
                      <p className="mutedLine">Best field: {String(selectedComparison?.diagnostics?.best_field ?? "Unavailable")}</p>
                      <p className="mutedLine">Worst field: {String(selectedComparison?.diagnostics?.worst_field ?? "Unavailable")}</p>
                    </article>
                    <article className="interactivePanel">
                      <p className="micro">Why this operator wins or loses</p>
                      <div className="attentionList">
                        <div className="attentionItem infoPanel">
                          <strong>Physics help</strong>
                          <p>{whatMatters.didPhysicsBeatClassical === true ? "Physics-informed correction currently beats the classical baseline at the metric level." : "Physics-informed correction has not yet beaten the classical baseline on the current metric summary."}</p>
                        </div>
                        <div className="attentionItem secondaryPanel">
                          <strong>Trustworthiness</strong>
                          <p>{String(selectedComparison?.diagnostic_summary?.trustworthiness ?? "guarded")}</p>
                        </div>
                        <div className="attentionItem warningPanel">
                          <strong>Missing evidence</strong>
                          <p>{directComparisonAvailable ? "Direct slice evidence is available for this selection." : "Aligned prediction exports are still missing, so this comparison remains report-level."}</p>
                        </div>
                      </div>
                    </article>
                    <article className="secondaryPanel">
                      <p className="micro">Correction field view</p>
                      {payloadAvailable(correctionSummaryPayload) ? (
                        <CorrectionSummary payload={correctionSummaryPayload as Record<string, unknown>} />
                      ) : (
                        <p className="mutedLine">{String(correctionSummaryPayload?.reason ?? "NN-minus-classical correction tensors are not exported on this host.")}</p>
                      )}
                    </article>
                  </div>
                  <FieldMetricBars metrics={selectedComparison?.per_field_metrics} />
                </div>
              ) : null}
            </div>
          ) : null}

          {room === "reports" ? (
            <div className="physicsRoomStack">
              <div className="physicsCardGrid">
                <article className="primaryPanel">
                  <p className="micro">Scientific report card</p>
                  {selectedRun ? (
                    <>
                      <h3>{selectedRun.manifest.experiment_id}</h3>
                      <p className="mutedLine">Dataset: {selectedRun.manifest.dataset_id}</p>
                      <p className="mutedLine">Result: {metricFamilyBadge(selectedRun.manifest.metric_family)}</p>
                      <p className="mutedLine">Weakness: {selectedRun.manifest.diagnostics_summary.failure_modes?.[0] ?? "Unavailable"}</p>
                      <p className="mutedLine">Recommendation: use with {selectedRun.manifest.comparison_readiness === "comparison_ready" ? "direct comparison panels" : "report-level caution only"}.</p>
                    </>
                  ) : <div className="emptyChart">Select a run to inspect its report card.</div>}
                </article>
                <article className="secondaryPanel">
                  <p className="micro">Execution provenance</p>
                  {selectedRun ? (
                    <dl className="detailList compactDetailList">
                      <div><dt>Notebook</dt><dd>{selectedRun.manifest.experiment_id.includes("mhd") ? "MHD_64.ipynb" : "turbulence.ipynb"}</dd></div>
                      <div><dt>Backend</dt><dd>{selectedRun.manifest.execution_backend ?? selectedRun.manifest.launch_mode}</dd></div>
                      <div><dt>Truth label</dt><dd>{selectedRun.manifest.source_truth_label ?? selectedRun.manifest.source_type}</dd></div>
                      <div><dt>Job ID</dt><dd>{selectedRun.manifest.job_id ?? "not assigned"}</dd></div>
                      <div><dt>Worker</dt><dd>{selectedRun.manifest.worker_id ?? "none"}</dd></div>
                      <div><dt>Node</dt><dd>{selectedRun.manifest.node ?? "unknown"}</dd></div>
                      <div><dt>Template</dt><dd>{selectedRun.manifest.template_id ?? "unmapped"}</dd></div>
                      <div><dt>Comparison state</dt><dd>{selectedRun.manifest.comparison_readiness}</dd></div>
                    </dl>
                  ) : null}
                </article>
              </div>

              <article className="primaryPanel">
                <p className="micro">Exports</p>
                <div className="tableWrap">
                  <table className="physicsTable">
                    <thead>
                      <tr>
                        <th>Run</th>
                        <th>JSON</th>
                        <th>CSV</th>
                        <th>PNG</th>
                        <th>PDF</th>
                        <th>Artifact completeness</th>
                      </tr>
                    </thead>
                    <tbody>
                      {reports.slice(0, 16).map((report) => (
                        <tr key={String(report.run_id)}>
                          <td>{String(report.experiment_id)}</td>
                          <td>{String(report.report_path ?? "Unavailable")}</td>
                          <td>{String(report.metrics_path ?? "Unavailable")}</td>
                          <td>{report.comparison_readiness === "comparison_ready" ? "supported later" : "unavailable"}</td>
                          <td>{report.comparison_readiness === "comparison_ready" ? "supported later" : "unavailable"}</td>
                          <td>{formatNumber(Number(report.artifact_completeness ?? 0), 2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </article>
            </div>
          ) : null}
        </motion.div>
      </AnimatePresence>
    </section>
  );
}
