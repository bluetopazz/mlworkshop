"use client";

import { useMemo, useState } from "react";

type GeometryPoint = {
  token: string;
  tokenId: number;
  x: number;
  y: number;
  z: number;
  position: number;
  probability: number;
  cluster: string;
};

type GeometryPrompt = {
  id: string;
  label: string;
  layer: number;
  colorByOptions: string[];
  points: GeometryPoint[];
};

type GeometryArtifact = {
  schemaVersion: string;
  label: string;
  sourceModel: string;
  exploratory: boolean;
  prompts: GeometryPrompt[];
};

function colorFor(point: GeometryPoint, colorBy: string) {
  if (colorBy === "probability") {
    const intensity = Math.max(0, Math.min(255, Math.round(point.probability * 255)));
    return `rgb(${255 - intensity}, ${120 + Math.round(intensity / 3)}, ${80})`;
  }
  if (colorBy === "cluster") {
    return point.cluster === "prompt" ? "#5c8dff" : point.cluster === "prediction" ? "#f59e0b" : "#22c55e";
  }
  return `hsl(${(point.position * 37) % 360} 70% 55%)`;
}

export function GeometryLab({ artifact }: { artifact: GeometryArtifact | null }) {
  const [promptId, setPromptId] = useState<string>(artifact?.prompts[0]?.id ?? "");
  const prompt = artifact?.prompts.find((item) => item.id === promptId) ?? artifact?.prompts[0] ?? null;
  const [colorBy, setColorBy] = useState<string>(prompt?.colorByOptions[0] ?? "position");
  const selected = useMemo(() => prompt?.points[0] ?? null, [prompt]);

  if (!artifact || !prompt) {
    return (
      <section className="panel" id="geometry">
        <header className="panelHeader">
          <div>
            <p className="eyebrow">3D MODEL GEOMETRY LAB</p>
            <h2>Exploratory Geometry Unavailable</h2>
            <p className="subtitle">No geometry artifact was found under `artifacts/model_geometry/`.</p>
          </div>
          <span className="statusPill">EXPLORATORY</span>
        </header>
      </section>
    );
  }

  return (
    <section className="panel" id="geometry">
      <header className="panelHeader">
        <div>
          <p className="eyebrow">3D MODEL GEOMETRY LAB</p>
          <h2>{artifact.label}</h2>
          <p className="subtitle">Exploratory projected token geometry for prompt trajectories, nearest-neighbor intuition, and future hidden-state analysis.</p>
        </div>
        <span className="statusPill">{artifact.exploratory ? "EXPLORATORY" : "ACTIVE"}</span>
      </header>
      <div className="twoColumn">
        <article className="modelCard">
          <p className="micro">Controls</p>
          <select className="evalTextInput" value={prompt.id} onChange={(event) => { setPromptId(event.target.value); setColorBy("position"); }}>
            {artifact.prompts.map((item) => <option value={item.id} key={item.id}>{item.label}</option>)}
          </select>
          <select className="evalTextInput" value={colorBy} onChange={(event) => setColorBy(event.target.value)}>
            {prompt.colorByOptions.map((item) => <option value={item} key={item}>{item}</option>)}
          </select>
          <dl className="compactDetails">
            <div><dt>Layer</dt><dd>{prompt.layer}</dd></div>
            <div><dt>Source model</dt><dd>{artifact.sourceModel}</dd></div>
            <div><dt>Selected token</dt><dd>{selected?.token ?? "Unavailable"}</dd></div>
            <div><dt>Color by</dt><dd>{colorBy}</dd></div>
          </dl>
        </article>
        <article className="modelCard">
          <p className="micro">Projected Trajectory</p>
          <svg className="sparkline" viewBox="0 0 520 220" role="img" aria-label="Geometry scatter plot">
            {prompt.points.map((point) => (
              <g key={`${point.token}-${point.position}`}>
                <circle
                  cx={260 + point.x * 90}
                  cy={110 - point.y * 80}
                  r={6 + point.z * 2}
                  fill={colorFor(point, colorBy)}
                  opacity={0.82}
                />
                <text x={268 + point.x * 90} y={114 - point.y * 80}>{point.token}</text>
              </g>
            ))}
          </svg>
          <p className="mutedLine">This is a lightweight projected scaffold, not a claim about global topology. Full hidden-state extraction remains future work.</p>
        </article>
      </div>
    </section>
  );
}
