"use client";

import { motion } from "framer-motion";
import { useEffect, useMemo, useState } from "react";

type GraphNode = Record<string, unknown> & {
  id: string;
  label: string;
  type: string;
  role?: string;
  tensor_shape?: Array<string | number>;
  position?: { x?: number; y?: number };
  params?: number;
};

type GraphEdge = Record<string, unknown> & {
  source: string;
  target: string;
  edge_type: string;
};

type TruthLayer = {
  id: string;
  layer_name: string;
  module_path?: string | null;
  layer_type: string;
  kind: string;
  input_shape?: unknown;
  output_shape?: unknown;
  params?: number;
  physics_role?: string;
  stage_depth?: number;
};

type TruthEdge = {
  source: string;
  target: string;
  edge_type: string;
};

type DisplayNode = {
  id: string;
  label: string;
  type: string;
  role: string;
  inputShape: number[];
  outputShape: number[];
  params: number;
  repeats: number;
  channels: number;
  x: number;
  y: number;
  width: number;
  height: number;
  depth: number;
  lane: number;
  order: number;
  sourceLayerIds: string[];
};

type DisplayEdge = {
  source: string;
  target: string;
  edgeType: string;
};

type ViewMode = "tensor" | "dag" | "coupling" | "expanded";
type ArchitectureFamily = "turbulenceHybrid" | "mhdHybrid" | "generic";
type StageBlueprint = {
  id: string;
  label: string;
  type: string;
  role: string;
  lane: number;
  order: number;
  optional?: boolean;
  forceRepeats?: number;
  match: (layer: TruthLayer) => boolean;
};
type BlueprintEdge = {
  source: string;
  target: string;
  edgeType: string;
};

const VIEW_OPTIONS: Array<{ id: ViewMode; label: string }> = [
  { id: "tensor", label: "Tensor Geometry" },
  { id: "dag", label: "Graph DAG" },
  { id: "coupling", label: "Physics Coupling" },
  { id: "expanded", label: "Expanded Blocks" },
];

function nodeColor(type: string) {
  switch (type) {
    case "constraint":
      return "#7fd6a4";
    case "projection":
      return "#f89540";
    case "correction_head":
      return "#ffb84d";
    case "latent":
      return "#cb4777";
    case "residual":
      return "#8db0fe";
    case "decoder":
      return "#f0f921";
    case "rollout":
      return "#ffffff";
    case "merge":
      return "#8e7dff";
    default:
      return "#f5efe1";
  }
}

function edgeColor(edgeType: string) {
  switch (edgeType) {
    case "physics_constraint":
      return "#7fd6a4";
    case "correction":
      return "#ff5a1f";
    case "skip_connection":
      return "#ffe28a";
    case "rollout":
      return "#79f2ff";
    case "residual":
      return "#c47bff";
    default:
      return "#ffb84d";
  }
}

function normalizeShape(value: unknown): number[] {
  if (Array.isArray(value) && value.length > 0 && typeof value[0] === "number") {
    return (value as number[]).map((item) => Number(item));
  }
  if (Array.isArray(value) && value.length > 0 && Array.isArray(value[0])) {
    return normalizeShape(value[0]);
  }
  return [];
}

function shapeText(shape: number[]) {
  return shape.length > 0 ? shape.join(" × ") : "shape unavailable";
}

function transitionShapeText(inputShape: number[], outputShape: number[]) {
  if (inputShape.length > 0 && outputShape.length > 0) return `${shapeText(inputShape)} → ${shapeText(outputShape)}`;
  if (outputShape.length > 0) return shapeText(outputShape);
  return shapeText(inputShape);
}

function channelCount(shape: number[]) {
  if (shape.length >= 5) return Number(shape[1] ?? 0);
  if (shape.length >= 4) return Number(shape[0] ?? 0);
  return Number(shape[0] ?? 0);
}

function spatialExtent(shape: number[]) {
  const dims = shape.length >= 5 ? shape.slice(2) : shape.length >= 4 ? shape.slice(1) : shape.slice(0, 3);
  return dims.length > 0 ? Math.max(1, Math.round(dims.reduce((sum, item) => sum + Number(item || 0), 0) / dims.length)) : 1;
}

function stageTypeFromText(text: string) {
  const lowered = text.toLowerCase();
  if (lowered.includes("projection") || lowered.includes("constraint")) return "constraint";
  if (lowered.includes("pressure") || lowered.includes("induction") || lowered.includes("corrector") || lowered.includes("correction")) return "correction_head";
  if (lowered.includes("latent")) return "latent";
  if (lowered.includes("merge") || lowered.includes("fusion") || lowered.includes("cat")) return "merge";
  if (lowered.includes("decoder") || lowered.includes("output")) return "decoder";
  if (lowered.includes("rollout")) return "rollout";
  if (lowered.includes("block") || lowered.includes("backbone")) return "residual";
  if (lowered.includes("stem") || lowered.includes("proj")) return "conv";
  return "field_branch";
}

function couplingRelevantText(text: string) {
  const lowered = text.toLowerCase();
  return lowered.includes("pressure")
    || lowered.includes("magnetic")
    || lowered.includes("constraint")
    || lowered.includes("projection")
    || lowered.includes("corrector")
    || lowered.includes("correction");
}

function layerPath(layer: TruthLayer) {
  return String(layer.module_path ?? layer.layer_name ?? "");
}

function detectArchitectureFamily(layers: TruthLayer[]): ArchitectureFamily {
  const text = layers.map((layer) => `${layer.layer_name} ${layer.module_path ?? ""}`).join(" ").toLowerCase();
  if (text.includes("pressure_head") || text.includes("flow_backbone")) return "turbulenceHybrid";
  if (text.includes("induction_head") || text.includes("transport_backbone") || text.includes("joint_corrector")) return "mhdHybrid";
  return "generic";
}

function countRepeatedBlocks(layers: TruthLayer[]) {
  const indices = new Set<number>();
  for (const layer of layers) {
    const match = blockMatch(layerPath(layer));
    if (match) indices.add(Number(match[2]));
  }
  return Math.max(indices.size, 1);
}

function blockIndexForLayer(layer: TruthLayer) {
  const match = blockMatch(layerPath(layer));
  return match ? Number(match[2]) : null;
}

function familyBlueprints(family: ArchitectureFamily, mode: ViewMode): { stages: StageBlueprint[]; edges: BlueprintEdge[] } | null {
  if (family === "turbulenceHybrid") {
    const expanded = mode === "expanded" || mode === "dag";
    const stages: StageBlueprint[] = [
      {
        id: "input_fields",
        label: "Input field stack",
        type: "field_branch",
        role: "density · pressure · temperature · velocity components",
        lane: 1,
        order: 0,
        match: (layer) => layer.kind === "input" && layer.layer_name === "x",
      },
      {
        id: "conditioning",
        label: "Conditioning constants",
        type: "field_branch",
        role: "global physical constants injected into transport volume",
        lane: 0,
        order: 0,
        match: (layer) => layer.kind === "input" && layer.layer_name === "constants",
      },
      {
        id: "encoder_fusion",
        label: "Input conditioning merge",
        type: "merge",
        role: "primitive fields fused with conditioning channels",
        lane: 1,
        order: 1,
        match: (layer) => layer.layer_name === "cat",
      },
      {
        id: "encoder_stem",
        label: "Encoder / stem",
        type: "conv",
        role: "lift primitive state into hidden transport channels",
        lane: 1,
        order: 2,
        match: (layer) => layerPath(layer) === "flow_backbone.in_proj",
      },
      {
        id: "flow_tower",
        label: expanded ? "Transport block" : "Residual transport tower",
        type: "residual",
        role: "iterative transport mixing with residual updates",
        lane: 1,
        order: 3,
        forceRepeats: expanded ? 1 : 5,
        match: (layer) => expanded
          ? layerPath(layer).startsWith("flow_backbone.blocks.")
          : layerPath(layer).startsWith("flow_backbone.blocks."),
      },
      {
        id: "latent_transport",
        label: "Latent transport operator",
        type: "latent",
        role: "compress transport state into density / temperature / velocity forecast",
        lane: 1,
        order: 4,
        match: (layer) => layerPath(layer) === "flow_backbone.out_proj" || ["add_5", "add_6", "add_7", "add_8", "add_9", "cat_1"].includes(layer.layer_name),
      },
      {
        id: "pressure_fusion",
        label: "Pressure branch fusion",
        type: "merge",
        role: "recombine input, latent state, and constants for EOS-aware correction",
        lane: 2,
        order: 5,
        match: (layer) => layer.layer_name === "cat_2",
      },
      {
        id: "pressure_stem",
        label: "Pressure head stem",
        type: "correction_head",
        role: "enter pressure correction branch",
        lane: 2,
        order: 6,
        match: (layer) => layerPath(layer) === "pressure_head.in_proj",
      },
      {
        id: "pressure_tower",
        label: expanded ? "Pressure block" : "Pressure residual tower",
        type: "correction_head",
        role: "branch refinement before thermodynamic projection",
        lane: 2,
        order: 7,
        forceRepeats: expanded ? 1 : 3,
        match: (layer) => layerPath(layer).startsWith("pressure_head.blocks."),
      },
      {
        id: "pressure_head",
        label: "Pressure correction head",
        type: "correction_head",
        role: "predict log-pressure delta",
        lane: 2,
        order: 8,
        match: (layer) => layerPath(layer) === "pressure_head.out_proj" || ["tanh", "mul"].includes(layer.layer_name),
      },
      {
        id: "eos_constraint",
        label: "EOS constraint manifold",
        type: "constraint",
        role: "safe log clamp / exponentiation for thermodynamic consistency",
        lane: 3,
        order: 9,
        match: (layer) => ["safe_log_positive", "clamp", "exp", "add_13"].includes(layer.layer_name),
      },
      {
        id: "decoder_output",
        label: "Output field stack",
        type: "decoder",
        role: "density · pressure · temperature · velocity forecast",
        lane: 1,
        order: 10,
        match: (layer) => ["cat_3", "output"].includes(layer.layer_name),
      },
    ];

    const edges: BlueprintEdge[] = [
      { source: "conditioning", target: "encoder_fusion", edgeType: "tensor_flow" },
      { source: "input_fields", target: "encoder_fusion", edgeType: "tensor_flow" },
      { source: "encoder_fusion", target: "encoder_stem", edgeType: "tensor_flow" },
      { source: "encoder_stem", target: "flow_tower", edgeType: "residual" },
      { source: "flow_tower", target: "latent_transport", edgeType: "tensor_flow" },
      { source: "input_fields", target: "pressure_fusion", edgeType: "skip_connection" },
      { source: "conditioning", target: "pressure_fusion", edgeType: "tensor_flow" },
      { source: "latent_transport", target: "pressure_fusion", edgeType: "correction" },
      { source: "pressure_fusion", target: "pressure_stem", edgeType: "tensor_flow" },
      { source: "pressure_stem", target: "pressure_tower", edgeType: "residual" },
      { source: "pressure_tower", target: "pressure_head", edgeType: "correction" },
      { source: "pressure_head", target: "eos_constraint", edgeType: "physics_constraint" },
      { source: "latent_transport", target: "decoder_output", edgeType: "tensor_flow" },
      { source: "eos_constraint", target: "decoder_output", edgeType: "correction" },
      { source: "decoder_output", target: "input_fields", edgeType: "rollout" },
    ];
    return { stages, edges };
  }

  if (family === "mhdHybrid") {
    const expanded = mode === "expanded" || mode === "dag";
    const stages: StageBlueprint[] = [
      {
        id: "input_fields",
        label: "Input field stack",
        type: "field_branch",
        role: "density · magnetic field · velocity components",
        lane: 1,
        order: 0,
        match: (layer) => layer.kind === "input" && layer.layer_name === "x",
      },
      {
        id: "conditioning",
        label: "Conditioning constants",
        type: "field_branch",
        role: "global MHD conditioning channels",
        lane: 0,
        order: 0,
        match: (layer) => layer.kind === "input" && layer.layer_name === "constants",
      },
      {
        id: "conservative_lift",
        label: "Conservative state lift",
        type: "merge",
        role: "convert primitive fields into transported conservative variables",
        lane: 1,
        order: 1,
        match: (layer) => ["build_conservative_transport_state"].includes(layer.layer_name),
      },
      {
        id: "transport_fusion",
        label: "Transport fusion",
        type: "merge",
        role: "primitive fields fused with conservative state and constants",
        lane: 1,
        order: 2,
        match: (layer) => layer.layer_name === "cat",
      },
      {
        id: "transport_stem",
        label: "Transport encoder / stem",
        type: "conv",
        role: "lift MHD state into transport backbone channels",
        lane: 1,
        order: 3,
        match: (layer) => layerPath(layer) === "transport_backbone.in_proj",
      },
      {
        id: "transport_tower",
        label: expanded ? "Transport block" : "Transport residual tower",
        type: "residual",
        role: "momentum and density transport with residual mixing",
        lane: 1,
        order: 4,
        forceRepeats: expanded ? 1 : 5,
        match: (layer) => layerPath(layer).startsWith("transport_backbone.blocks."),
      },
      {
        id: "transport_projection",
        label: "Transport projection",
        type: "latent",
        role: "project hidden transport state into density and momentum deltas",
        lane: 1,
        order: 5,
        match: (layer) => layerPath(layer) === "transport_backbone.out_proj" || ["log", "tanh", "mul", "add_5", "exp"].includes(layer.layer_name),
      },
      {
        id: "velocity_decode",
        label: "Momentum → velocity decode",
        type: "latent",
        role: "recover velocity channels from transported momentum state",
        lane: 1,
        order: 6,
        match: (layer) => layer.layer_name === "momentum_to_velocity",
      },
      {
        id: "induction_fusion",
        label: "Induction branch fusion",
        type: "merge",
        role: "combine primitive state with transported latent state",
        lane: 2,
        order: 7,
        match: (layer) => ["stack", "cat_1", "unpack_primitive_state"].includes(layer.layer_name),
      },
      {
        id: "induction_stem",
        label: "Induction head stem",
        type: "correction_head",
        role: "enter magnetic update branch",
        lane: 2,
        order: 8,
        match: (layer) => layerPath(layer) === "induction_head.in_proj",
      },
      {
        id: "induction_tower",
        label: expanded ? "Induction block" : "Induction residual tower",
        type: "correction_head",
        role: "magnetic feature transport before projection",
        lane: 2,
        order: 9,
        forceRepeats: expanded ? 1 : 4,
        match: (layer) => layerPath(layer).startsWith("induction_head.blocks."),
      },
      {
        id: "magnetic_head",
        label: "Magnetic correction head",
        type: "correction_head",
        role: "predict raw magnetic delta field",
        lane: 2,
        order: 10,
        match: (layer) => layerPath(layer) === "induction_head.out_proj" || ["add_13", "add_14", "add_15"].includes(layer.layer_name),
      },
      {
        id: "div_projection",
        label: "Divergence-free projection",
        type: "constraint",
        role: "spectral cleanup for magnetic field topology",
        lane: 3,
        order: 11,
        match: (layer) => layer.layer_name === "spectral_divergence_free_projection",
      },
      {
        id: "primitive_pack",
        label: "Primitive state pack",
        type: "merge",
        role: "recompose transported density, magnetic field, and velocity state",
        lane: 1,
        order: 12,
        match: (layer) => layer.layer_name === "pack_primitive_state",
      },
      {
        id: "corrector_fusion",
        label: "Joint corrector fusion",
        type: "merge",
        role: "prepare full primitive state for residual cleanup branch",
        lane: 2,
        order: 13,
        match: (layer) => layer.layer_name === "cat_2",
      },
      {
        id: "corrector_stem",
        label: "Joint corrector stem",
        type: "correction_head",
        role: "enter global residual cleanup branch",
        lane: 2,
        order: 14,
        match: (layer) => layerPath(layer) === "joint_corrector.in_proj",
      },
      {
        id: "corrector_tower",
        label: expanded ? "Corrector block" : "Joint corrector tower",
        type: "correction_head",
        role: "global residual cleanup across full MHD state",
        lane: 2,
        order: 15,
        forceRepeats: expanded ? 1 : 2,
        match: (layer) => layerPath(layer).startsWith("joint_corrector.blocks."),
      },
      {
        id: "corrector_projection",
        label: "Corrector projection",
        type: "correction_head",
        role: "predict full-state residual correction",
        lane: 2,
        order: 16,
        match: (layer) => layerPath(layer) === "joint_corrector.out_proj" || ["tanh_1", "mul_1", "add_18"].includes(layer.layer_name),
      },
      {
        id: "div_cleanup",
        label: "Magnetic cleanup projection",
        type: "constraint",
        role: "final divergence-free projection after joint correction",
        lane: 3,
        order: 17,
        match: (layer) => layer.layer_name === "spectral_divergence_free_projection_1",
      },
      {
        id: "decoder_output",
        label: "Output field stack",
        type: "decoder",
        role: "density · magnetic field · velocity forecast",
        lane: 1,
        order: 18,
        match: (layer) => ["pack_primitive_state_1", "output"].includes(layer.layer_name),
      },
    ];

    const edges: BlueprintEdge[] = [
      { source: "input_fields", target: "conservative_lift", edgeType: "tensor_flow" },
      { source: "conditioning", target: "transport_fusion", edgeType: "tensor_flow" },
      { source: "input_fields", target: "transport_fusion", edgeType: "tensor_flow" },
      { source: "conservative_lift", target: "transport_fusion", edgeType: "merge" },
      { source: "transport_fusion", target: "transport_stem", edgeType: "tensor_flow" },
      { source: "transport_stem", target: "transport_tower", edgeType: "residual" },
      { source: "transport_tower", target: "transport_projection", edgeType: "tensor_flow" },
      { source: "transport_projection", target: "velocity_decode", edgeType: "tensor_flow" },
      { source: "input_fields", target: "induction_fusion", edgeType: "skip_connection" },
      { source: "velocity_decode", target: "induction_fusion", edgeType: "correction" },
      { source: "induction_fusion", target: "induction_stem", edgeType: "tensor_flow" },
      { source: "induction_stem", target: "induction_tower", edgeType: "residual" },
      { source: "induction_tower", target: "magnetic_head", edgeType: "correction" },
      { source: "magnetic_head", target: "div_projection", edgeType: "physics_constraint" },
      { source: "velocity_decode", target: "primitive_pack", edgeType: "tensor_flow" },
      { source: "div_projection", target: "primitive_pack", edgeType: "correction" },
      { source: "primitive_pack", target: "corrector_fusion", edgeType: "tensor_flow" },
      { source: "conditioning", target: "corrector_fusion", edgeType: "tensor_flow" },
      { source: "corrector_fusion", target: "corrector_stem", edgeType: "tensor_flow" },
      { source: "corrector_stem", target: "corrector_tower", edgeType: "residual" },
      { source: "corrector_tower", target: "corrector_projection", edgeType: "correction" },
      { source: "corrector_projection", target: "div_cleanup", edgeType: "physics_constraint" },
      { source: "div_cleanup", target: "decoder_output", edgeType: "correction" },
      { source: "decoder_output", target: "input_fields", edgeType: "rollout" },
    ];
    return { stages, edges };
  }

  return null;
}

function topLevelLabel(layer: TruthLayer) {
  const path = layer.module_path ?? layer.layer_name;
  const [prefix] = path.split(".");
  const base = prefix.replaceAll("_", " ");
  if (layer.kind === "input") {
    if (layer.layer_name === "x") return "Input field stack";
    if (layer.layer_name === "constants") return "Conditioning constants";
    return layer.layer_name.replaceAll("_", " ");
  }
  if (layer.kind === "merge") {
    if (layer.layer_name === "cat") return path.includes("pressure") || path.includes("induction") ? "branch fusion" : "field fusion";
    return layer.layer_name.replaceAll("_", " ");
  }
  if (path.endsWith(".in_proj")) return `${base} stem`;
  if (path.endsWith(".out_proj")) {
    if (prefix.includes("flow")) return "flow projection";
    if (prefix.includes("pressure")) return "pressure delta";
    if (prefix.includes("transport")) return "transport projection";
    if (prefix.includes("induction")) return "magnetic delta";
    if (prefix.includes("joint")) return "joint cleanup projection";
    return `${base} output`;
  }
  if (layer.layer_type === "output") return "Output forecast";
  return path.replaceAll(".", " ").replaceAll("_", " ");
}

function blockMatch(path: string) {
  return path.match(/^(.+?\.blocks)\.(\d+)\./);
}

function buildTruthDisplayGraph(truthPayload: Record<string, unknown>, mode: ViewMode): { nodes: DisplayNode[]; edges: DisplayEdge[] } {
  const layers = (Array.isArray(truthPayload.layers) ? truthPayload.layers : []) as TruthLayer[];
  const edges = (Array.isArray(truthPayload.edges) ? truthPayload.edges : []) as TruthEdge[];
  const family = detectArchitectureFamily(layers);
  const blueprint = familyBlueprints(family, mode);

  if (blueprint) {
    const displayNodes: DisplayNode[] = [];
    const nodeMap = new Map<string, DisplayNode>();
    const stageInstanceIds = new Map<string, string[]>();

    for (const stage of blueprint.stages) {
      const stageLayers = layers.filter(stage.match);
      if (stageLayers.length === 0) {
        if (stage.optional) continue;
        continue;
      }
      const repeatCount = countRepeatedBlocks(stageLayers);
      if ((mode === "expanded" || mode === "dag") && stage.forceRepeats === 1 && repeatCount > 1) {
        const grouped = new Map<number, TruthLayer[]>();
        for (const layer of stageLayers) {
          const blockIndex = blockIndexForLayer(layer);
          if (blockIndex === null) continue;
          grouped.set(blockIndex, [...(grouped.get(blockIndex) ?? []), layer]);
        }
        const instanceIds: string[] = [];
        const orders = [...grouped.keys()].sort((left, right) => left - right);
        for (const blockIndex of orders) {
          const blockLayers = grouped.get(blockIndex) ?? [];
          const first = blockLayers[0];
          const last = blockLayers[blockLayers.length - 1];
          const inputShape = normalizeShape(first.input_shape);
          const outputShape = normalizeShape(last.output_shape);
          const params = blockLayers.reduce((sum, layer) => sum + Number(layer.params ?? 0), 0);
          const channels = Math.max(channelCount(outputShape), channelCount(inputShape), 1);
          const nodeId = `${stage.id}_${blockIndex}`;
          const node: DisplayNode = {
            id: nodeId,
            label: `${stage.label} ${blockIndex + 1}`,
            type: stage.type,
            role: stage.role,
            inputShape,
            outputShape,
            params,
            repeats: 1,
            channels,
            x: 0,
            y: 0,
            width: 0,
            height: 0,
            depth: 0,
            lane: stage.lane,
            order: stage.order + (blockIndex + 1) * 0.12,
            sourceLayerIds: blockLayers.map((layer) => layer.id),
          };
          displayNodes.push(node);
          nodeMap.set(node.id, node);
          instanceIds.push(nodeId);
        }
        stageInstanceIds.set(stage.id, instanceIds);
        continue;
      }
      const first = stageLayers[0];
      const last = stageLayers[stageLayers.length - 1];
      const inputShape = normalizeShape(first.input_shape);
      const outputShape = normalizeShape(last.output_shape);
      const params = stageLayers.reduce((sum, layer) => sum + Number(layer.params ?? 0), 0);
      const repeats = stage.forceRepeats ?? repeatCount;
      const channels = Math.max(channelCount(outputShape), channelCount(inputShape), 1);
      const node: DisplayNode = {
        id: stage.id,
        label: stage.label,
        type: stage.type,
        role: stage.role,
        inputShape,
        outputShape,
        params,
        repeats,
        channels,
        x: 0,
        y: 0,
        width: 0,
        height: 0,
        depth: 0,
        lane: stage.lane,
        order: stage.order,
        sourceLayerIds: stageLayers.map((layer) => layer.id),
      };
      displayNodes.push(node);
      nodeMap.set(node.id, node);
      stageInstanceIds.set(stage.id, [stage.id]);
    }

    const displayEdges: DisplayEdge[] = [];
    for (const edge of blueprint.edges) {
      const sourceIds = stageInstanceIds.get(edge.source) ?? [];
      const targetIds = stageInstanceIds.get(edge.target) ?? [];
      if (sourceIds.length === 0 || targetIds.length === 0) continue;
      displayEdges.push({
        source: sourceIds[sourceIds.length - 1],
        target: targetIds[0],
        edgeType: edge.edgeType,
      });
    }
    if (mode === "expanded" || mode === "dag") {
      for (const instanceIds of stageInstanceIds.values()) {
        if (instanceIds.length < 2) continue;
        for (let index = 0; index < instanceIds.length - 1; index += 1) {
          displayEdges.push({
            source: instanceIds[index],
            target: instanceIds[index + 1],
            edgeType: "residual",
          });
        }
      }
    }

    const spacing = mode === "expanded" ? 152 : mode === "dag" ? 166 : 190;
    const laneGap = mode === "coupling" ? 184 : 170;
    const positionedNodes = [...displayNodes].sort((left, right) => left.order - right.order || left.lane - right.lane);
    for (const [index, node] of positionedNodes.entries()) {
      node.width = mode === "dag"
        ? Math.max(176, Math.min(220, 164 + node.channels * 1.1 + Math.min(node.repeats, 6) * 7))
        : Math.max(176, Math.min(272, 172 + node.channels * 1.45 + Math.min(node.repeats, 8) * 10));
      node.height = mode === "coupling"
        ? Math.max(92, Math.min(134, 92 + spatialExtent(node.outputShape.length > 0 ? node.outputShape : node.inputShape) * 0.45))
        : Math.max(96, Math.min(156, 94 + spatialExtent(node.outputShape.length > 0 ? node.outputShape : node.inputShape) * 0.58));
      node.depth = Math.max(5, Math.min(22, Math.round(node.channels / 4) + Math.min(node.repeats, 6)));
      node.x = mode === "expanded" || mode === "dag" ? 150 + index * 126 : 150 + node.order * spacing;
      node.y = 150 + node.lane * laneGap;
    }

    return { nodes: positionedNodes, edges: displayEdges };
  }

  const displayNodes = new Map<string, DisplayNode>();
  const layerToDisplay = new Map<string, string>();

  function makeNode(id: string, label: string, role: string, sourceLayers: TruthLayer[], repeats = 1): DisplayNode {
    const first = sourceLayers[0];
    const last = sourceLayers[sourceLayers.length - 1];
    const inputShape = normalizeShape(first?.input_shape);
    const outputShape = normalizeShape(last?.output_shape);
    const params = sourceLayers.reduce((sum, layer) => sum + Number(layer.params ?? 0), 0);
    const channels = Math.max(channelCount(outputShape), channelCount(inputShape), 1);
    return {
      id,
      label,
      type: stageTypeFromText(`${label} ${role}`),
      role,
      inputShape,
      outputShape,
      params,
      repeats,
      channels,
      x: 0,
      y: 0,
      width: 0,
      height: 0,
      depth: 0,
      lane: 0,
      order: 0,
      sourceLayerIds: sourceLayers.map((layer) => layer.id),
    };
  }

  const groupedBlocks = new Map<string, Map<number, TruthLayer[]>>();
  for (const layer of layers) {
    const path = layer.module_path ?? "";
    const match = blockMatch(path);
    if (!match) continue;
    const prefix = match[1];
    const blockIndex = Number(match[2]);
    const byIndex = groupedBlocks.get(prefix) ?? new Map<number, TruthLayer[]>();
    byIndex.set(blockIndex, [...(byIndex.get(blockIndex) ?? []), layer]);
    groupedBlocks.set(prefix, byIndex);
  }

  for (const layer of layers) {
    const path = layer.module_path ?? "";
    const match = blockMatch(path);
    if (match) continue;
    const keep = layer.kind === "input"
      || layer.kind === "merge"
      || path.endsWith(".in_proj")
      || path.endsWith(".out_proj")
      || layer.layer_type === "output"
      || path.includes("spectral_divergence_free_projection");
    if (!keep) continue;
    const label = topLevelLabel(layer);
    const role = String(layer.physics_role ?? layer.layer_type);
    if (mode === "coupling" && !couplingRelevantText(`${label} ${role}`) && layer.kind !== "input") continue;
    const node = makeNode(layer.id, label, role, [layer]);
    displayNodes.set(node.id, node);
    layerToDisplay.set(layer.id, node.id);
  }

  for (const [prefix, blockMap] of groupedBlocks.entries()) {
    const blocks = [...blockMap.entries()].sort((left, right) => left[0] - right[0]);
    const baseLabel = prefix.split(".")[0].replaceAll("_", " ");
    if (mode === "expanded" || mode === "dag") {
      for (const [blockIndex, blockLayers] of blocks) {
        const label = `${baseLabel} block ${blockIndex + 1}`;
        const role = String(blockLayers[0]?.physics_role ?? "residual operator");
        const node = makeNode(`${prefix}.${blockIndex}`, label, role, blockLayers);
        displayNodes.set(node.id, node);
        for (const blockLayer of blockLayers) layerToDisplay.set(blockLayer.id, node.id);
      }
    } else {
      const flatLayers = blocks.flatMap(([, blockLayers]) => blockLayers);
      const label = `${baseLabel} blocks ×${blocks.length}`;
      const role = String(flatLayers[0]?.physics_role ?? "residual operator");
      if (mode === "coupling" && !couplingRelevantText(`${label} ${role}`)) continue;
      const node = makeNode(prefix, label, role, flatLayers, blocks.length);
      displayNodes.set(node.id, node);
      for (const blockLayer of flatLayers) layerToDisplay.set(blockLayer.id, node.id);
    }
  }

  const displayEdges: DisplayEdge[] = [];
  const seenEdges = new Set<string>();
  for (const edge of edges) {
    const source = layerToDisplay.get(edge.source);
    const target = layerToDisplay.get(edge.target);
    if (!source || !target || source === target) continue;
    const sourceNode = displayNodes.get(source);
    const targetNode = displayNodes.get(target);
    if (!sourceNode || !targetNode) continue;
    if (mode === "coupling" && !couplingRelevantText(`${sourceNode.label} ${sourceNode.role} ${targetNode.label} ${targetNode.role}`)) continue;
    const key = `${source}->${target}:${edge.edge_type}`;
    if (seenEdges.has(key)) continue;
    seenEdges.add(key);
    displayEdges.push({ source, target, edgeType: edge.edge_type });
  }

  const depths = new Map<string, number>();
  const incoming = new Map<string, number>();
  const outgoing = new Map<string, string[]>();
  for (const node of displayNodes.values()) {
    incoming.set(node.id, 0);
    outgoing.set(node.id, []);
  }
  for (const edge of displayEdges) {
    incoming.set(edge.target, (incoming.get(edge.target) ?? 0) + 1);
    outgoing.set(edge.source, [...(outgoing.get(edge.source) ?? []), edge.target]);
  }
  const queue = [...displayNodes.values()].filter((node) => (incoming.get(node.id) ?? 0) === 0);
  while (queue.length > 0) {
    const node = queue.shift()!;
    const depth = depths.get(node.id) ?? 0;
    for (const next of outgoing.get(node.id) ?? []) {
      depths.set(next, Math.max(depths.get(next) ?? 0, depth + 1));
      incoming.set(next, (incoming.get(next) ?? 1) - 1);
      if ((incoming.get(next) ?? 0) === 0) queue.push(displayNodes.get(next)!);
    }
  }

  const laneCounts = new Map<string, number>();
  const nodes = [...displayNodes.values()].sort((left, right) => (depths.get(left.id) ?? 0) - (depths.get(right.id) ?? 0));
  for (const node of nodes) {
    const depth = depths.get(node.id) ?? 0;
    const lane = node.type === "constraint"
      ? 3
      : node.type === "correction_head" || node.type === "merge"
        ? 2
        : node.label.toLowerCase().includes("constants")
          ? 3
          : 1;
    const laneKey = `${depth}:${lane}`;
    const laneIndex = laneCounts.get(laneKey) ?? 0;
    laneCounts.set(laneKey, laneIndex + 1);
    node.width = mode === "dag" ? 176 : Math.max(128, Math.min(250, 124 + node.channels * 2.4 + node.repeats * 9));
    node.height = mode === "dag" ? 88 : Math.max(76, Math.min(148, 78 + spatialExtent(node.outputShape.length > 0 ? node.outputShape : node.inputShape) * 0.68));
    node.depth = Math.max(3, Math.min(18, Math.round(node.channels / 3) + Math.min(node.repeats, 4)));
    node.x = 140 + depth * (mode === "expanded" ? 155 : 215);
    node.y = 140 + lane * 150 + laneIndex * 118;
    node.lane = lane;
    node.order = depth;
  }

  return { nodes, edges: displayEdges };
}

function buildFallbackDisplayGraph(payload: Record<string, unknown> | null): { nodes: DisplayNode[]; edges: DisplayEdge[] } {
  const nodes = (Array.isArray(payload?.nodes) ? payload?.nodes : []) as GraphNode[];
  const edges = (Array.isArray(payload?.edges) ? payload?.edges : []) as GraphEdge[];
  return {
    nodes: nodes.map((node, index) => ({
      id: node.id,
      label: node.label,
      type: node.type,
      role: String(node.role ?? "operator stage"),
      inputShape: [],
      outputShape: normalizeShape(node.tensor_shape),
      params: Number(node.params ?? 0),
      repeats: 1,
      channels: Math.max(channelCount(normalizeShape(node.tensor_shape)), 1),
      x: 140 + index * 190,
      y: 260 + Number(node.position?.y ?? 0) * 0.5,
      width: 160,
      height: 88,
      depth: 6,
      lane: 0,
      order: index,
      sourceLayerIds: [node.id],
    })),
    edges: edges.map((edge) => ({ source: edge.source, target: edge.target, edgeType: edge.edge_type })),
  };
}

export function NeuralArchitectureCinema({
  payload,
  truthPayload,
}: {
  payload: Record<string, unknown> | null;
  truthPayload?: Record<string, unknown> | null;
}) {
  const [viewMode, setViewMode] = useState<ViewMode>("tensor");
  const [phaseIndex, setPhaseIndex] = useState(0);
  const [isPlaying, setIsPlaying] = useState(true);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [zoom, setZoom] = useState(1);

  const display = useMemo(
    () => truthPayload && Array.isArray(truthPayload.layers) ? buildTruthDisplayGraph(truthPayload, viewMode) : buildFallbackDisplayGraph(payload),
    [payload, truthPayload, viewMode],
  );
  const nodes = display.nodes;
  const edges = display.edges;

  useEffect(() => {
    if (!isPlaying || nodes.length === 0) return;
    const timer = window.setInterval(() => {
      setPhaseIndex((current) => (current + 1) % nodes.length);
    }, 1350);
    return () => window.clearInterval(timer);
  }, [isPlaying, nodes.length]);

  const safePhaseIndex = nodes.length > 0 ? Math.min(phaseIndex, nodes.length - 1) : 0;
  const activeNode = nodes.find((node) => node.id === (hoveredNodeId ?? nodes[safePhaseIndex]?.id)) ?? null;

  if (nodes.length === 0) {
    return (
      <article className="secondaryPanel architectureUnavailablePanel">
        <p className="micro">Operator observatory</p>
        <p className="mutedLine">No traced architecture payload is linked to this model/dataset pair.</p>
      </article>
    );
  }

  const width = Math.max(1540, ...nodes.map((node) => node.x + node.width / 2 + 200));
  const height = Math.max(760, ...nodes.map((node) => node.y + node.height / 2 + 180));
  const laneLabels = [
    { lane: 0, label: "Conditioning / rollout" },
    { lane: 1, label: "Primary transport path" },
    { lane: 2, label: "Physics correction branch" },
    { lane: 3, label: "Constraint manifold" },
  ].filter((item) => nodes.some((node) => node.lane === item.lane));

  return (
    <div className="neuralArchitectureCinema">
      <div className="neuralArchitectureToolbar">
        <div className="timelineControls">
          <ActionPill label="Playback" value={isPlaying ? "Live" : "Paused"} tone={isPlaying ? "warm" : "cool"} />
          <button type="button" className="timelineButton" onClick={() => setIsPlaying((current) => !current)}>
            {isPlaying ? "Pause flow" : "Resume flow"}
          </button>
          <label className="timelineRangeLabel">
            <span>Phase scrubber</span>
            <input
              type="range"
              min={0}
              max={Math.max(nodes.length - 1, 0)}
              value={safePhaseIndex}
              onChange={(event) => {
                setIsPlaying(false);
                setPhaseIndex(Number(event.target.value));
              }}
            />
          </label>
          <label className="timelineRangeLabel architectureZoomLabel">
            <span>Zoom</span>
            <input
              type="range"
              min={0.7}
              max={1.5}
              step={0.05}
              value={zoom}
              onChange={(event) => setZoom(Number(event.target.value))}
            />
          </label>
        </div>
        <div className="neuralArchitectureLegend">
          {VIEW_OPTIONS.map((option) => (
            <button
              key={option.id}
              type="button"
              className={`architectureViewPill ${viewMode === option.id ? "architectureViewPill-active" : ""}`}
              onClick={() => setViewMode(option.id)}
            >
              {option.label}
            </button>
          ))}
        </div>
      </div>
      <div className="neuralArchitectureLegend semanticLegend">
        {["field_branch", "conv", "residual", "merge", "latent", "correction_head", "constraint", "decoder", "rollout"].map((type) => (
          <span key={type}>
            <i style={{ backgroundColor: nodeColor(type) }} />
            {type.replaceAll("_", " ")}
          </span>
        ))}
      </div>
      <div className="neuralArchitectureViewport">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="neuralArchitectureSvg"
          role="img"
          aria-label="Scientific neural operator observatory"
          style={{ transform: `scale(${zoom})`, transformOrigin: "top left" }}
        >
          <defs>
            <linearGradient id="neural-architecture-backdrop" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="rgba(255,184,77,0.12)" />
              <stop offset="60%" stopColor="rgba(255,90,31,0.04)" />
              <stop offset="100%" stopColor="rgba(121,242,255,0.10)" />
            </linearGradient>
          </defs>
          <rect x="0" y="0" width={width} height={height} fill="url(#neural-architecture-backdrop)" />
          {viewMode !== "dag" ? laneLabels.map((lane) => {
            const y = 76 + lane.lane * (viewMode === "coupling" ? 184 : 170);
            return (
              <g key={lane.label}>
                <line x1="48" x2={width - 48} y1={y} y2={y} stroke="rgba(245,239,225,0.08)" strokeDasharray="10 12" />
                <text x="58" y={y - 10} className="neuralArchitectureLaneLabel">{lane.label}</text>
              </g>
            );
          }) : null}
          {edges.map((edge, index) => {
            const source = nodes.find((node) => node.id === edge.source);
            const target = nodes.find((node) => node.id === edge.target);
            if (!source || !target) return null;
            const startX = source.x + source.width / 2 - 10;
            const startY = source.y;
            const endX = target.x - target.width / 2 + 10;
            const endY = target.y;
            const curvature = edge.edgeType === "skip_connection" || edge.edgeType === "rollout" ? 120 : 72;
            const path = `M ${startX} ${startY} C ${startX + curvature} ${startY}, ${endX - curvature} ${endY}, ${endX} ${endY}`;
            const sourceIndex = nodes.findIndex((node) => node.id === source.id);
            const targetIndex = nodes.findIndex((node) => node.id === target.id);
            const edgeIsActive = sourceIndex <= safePhaseIndex && targetIndex >= safePhaseIndex - 1;
            return (
              <g key={`${edge.source}-${edge.target}-${index}`}>
                <path
                  d={path}
                  className={`neuralArchitectureEdge neuralArchitectureEdge-${edge.edgeType}`}
                  stroke={edgeColor(edge.edgeType)}
                  strokeDasharray={edge.edgeType === "skip_connection" ? "7 9" : edge.edgeType === "physics_constraint" ? "4 7" : edge.edgeType === "rollout" ? "10 7" : "0"}
                  strokeWidth={viewMode === "coupling" && edge.edgeType === "physics_constraint" ? 4.8 : edgeIsActive ? 4 : 2.1}
                  opacity={viewMode === "coupling" || edgeIsActive ? 0.94 : 0.52}
                />
                <motion.circle
                  r={edge.edgeType === "rollout" ? 6 : 4.8}
                  fill={edgeColor(edge.edgeType)}
                  animate={{ offsetDistance: ["0%", "100%"], opacity: edgeIsActive ? [0.16, 1, 0.16] : [0.08, 0.28, 0.08] }}
                  transition={{ duration: edge.edgeType === "skip_connection" ? 1.8 : 1.3, repeat: Infinity, ease: "linear" }}
                  style={{ offsetPath: `path('${path}')` as never }}
                />
              </g>
            );
          })}
          {nodes.map((node, index) => {
            const color = nodeColor(node.type);
            const isActive = index === safePhaseIndex || hoveredNodeId === node.id;
            const left = node.x - node.width / 2;
            const top = node.y - node.height / 2;
            const layers = viewMode === "dag" ? 1 : Math.max(2, Math.min(8, Math.round(node.depth / 2)));
            return (
              <g
                key={node.id}
                transform={`translate(${left}, ${top})`}
                onMouseEnter={() => setHoveredNodeId(node.id)}
                onMouseLeave={() => setHoveredNodeId(null)}
                className="neuralArchitectureNode"
              >
                {Array.from({ length: layers }).map((_, layerIndex) => {
                  const dx = (layers - layerIndex - 1) * 5;
                  const dy = (layers - layerIndex - 1) * -4;
                  const opacity = 0.1 + layerIndex * 0.07;
                  return (
                    <rect
                      key={`${node.id}-layer-${layerIndex}`}
                      x={dx}
                      y={dy}
                      width={node.width}
                      height={node.height}
                      rx={viewMode === "dag" ? 16 : 18}
                      fill={`rgba(8, 12, 18, ${Math.min(opacity + (isActive ? 0.12 : 0), 0.78)})`}
                      stroke={color}
                      strokeOpacity={0.24 + layerIndex * 0.08}
                    />
                  );
                })}
                <motion.rect
                  x={0}
                  y={0}
                  width={node.width}
                  height={node.height}
                  rx={viewMode === "dag" ? 16 : 20}
                  fill={isActive ? "rgba(255,255,255,0.10)" : "rgba(9,13,19,0.82)"}
                  stroke={color}
                  strokeWidth={isActive ? 3 : 1.8}
                  animate={isActive ? { scale: [1, 1.02, 1] } : { scale: 1 }}
                  transition={{ duration: 1.1, repeat: isActive ? Infinity : 0 }}
                />
                <text x="14" y="22" className="neuralArchitectureNodeType">{node.type.replaceAll("_", " ")}</text>
                <text x="14" y="44" className="neuralArchitectureNodeLabel">{node.label}</text>
                <text x="14" y="63" className="neuralArchitectureNodeRole">{node.role.slice(0, 64)}</text>
                <text x="14" y={node.height - 30} className="neuralArchitectureNodeShape">{transitionShapeText(node.inputShape, node.outputShape)}</text>
                <text x="14" y={node.height - 14} className="neuralArchitectureNodeShape">{node.params.toLocaleString()} params</text>
                {node.repeats > 1 ? <text x={node.width - 14} y="22" textAnchor="end" className="neuralArchitectureNodeBadge">×{node.repeats}</text> : null}
                {node.channels > 0 ? <text x={node.width - 14} y={node.height - 14} textAnchor="end" className="neuralArchitectureNodeBadge">{node.channels} ch</text> : null}
                {viewMode !== "dag" ? (
                  <>
                    <polygon
                      points={`${node.width},0 ${node.width + node.depth},${-node.depth} ${node.width + node.depth},${node.height - node.depth} ${node.width},${node.height}`}
                      fill={color}
                      opacity={0.12}
                    />
                    <polygon
                      points={`0,${node.height} ${node.width},${node.height} ${node.width + node.depth},${node.height - node.depth} ${node.depth},${node.height - node.depth}`}
                      fill={color}
                      opacity={0.08}
                    />
                  </>
                ) : null}
              </g>
            );
          })}
        </svg>
      </div>
      {activeNode ? (
        <div className="neuralArchitectureDetails">
          <div>
            <p className="micro">Focused layer</p>
            <h3>{activeNode.label}</h3>
            <p className="mutedLine">{activeNode.role}</p>
          </div>
          <div className="neuralArchitectureDetailGrid">
            <DetailMetric label="Input" value={shapeText(activeNode.inputShape)} />
            <DetailMetric label="Output" value={shapeText(activeNode.outputShape)} />
            <DetailMetric label="Params" value={activeNode.params.toLocaleString()} />
            <DetailMetric label="Repeats" value={String(activeNode.repeats)} />
          </div>
        </div>
      ) : null}
    </div>
  );
}

function ActionPill({ label, value, tone }: { label: string; value: string; tone: "warm" | "cool" }) {
  return (
    <div className={`actionPill actionPill-${tone}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function DetailMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="neuralArchitectureDetailMetric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}
