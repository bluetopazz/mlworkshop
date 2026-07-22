from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Optional
import json
import os
import time
import numpy as np

from .config import GraphUpdateConfig

def now_unix() -> float:
    return float(time.time())

def atomic_write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)
    return path

def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))

@dataclass
class GraphNode:
    node_id: int
    label: str
    node_type: str = "concept"
    created_at: float = field(default_factory=now_unix)
    last_seen_at: float = field(default_factory=now_unix)
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class GraphEdge:
    src: int
    dst: int
    weight: float
    relation: str = "related_to"
    confidence: float = 1.0
    reliability: float = 1.0
    evidence_count: int = 1
    created_at: float = field(default_factory=now_unix)
    last_updated_at: float = field(default_factory=now_unix)
    metadata: dict[str, Any] = field(default_factory=dict)

class DynamicGraphMemory:
    def __init__(self, cfg: GraphUpdateConfig):
        self.cfg = cfg
        self.nodes: dict[int, GraphNode] = {}
        self.label_to_id: dict[str, int] = {}
        self.edges: dict[tuple[int, int, str], GraphEdge] = {}
        self.next_node_id = 0
        self.write_attempts = 0
        self.write_accepts = 0
        self.pruned_edges_total = 0

    def get_or_create_node(self, label: str, node_type: str = "concept", metadata: Optional[dict[str, Any]] = None) -> int:
        label_norm = label.strip().lower()
        if label_norm in self.label_to_id:
            node_id = self.label_to_id[label_norm]
            self.nodes[node_id].last_seen_at = now_unix()
            return node_id

        node_id = self.next_node_id
        self.next_node_id += 1
        self.nodes[node_id] = GraphNode(
            node_id=node_id,
            label=label.strip(),
            node_type=node_type,
            metadata=metadata or {},
        )
        self.label_to_id[label_norm] = node_id
        return node_id

    def strengthen_edge(
        self,
        src_label: str,
        dst_label: str,
        relation: str = "related_to",
        evidence: float = 1.0,
        confidence: float = 1.0,
        reliability: float = 1.0,
        confirmed: bool = False,
        metadata: Optional[dict[str, Any]] = None,
    ) -> bool:
        self.write_attempts += 1

        if not self.cfg.enabled:
            return False

        if confidence < self.cfg.min_confidence_to_write:
            return False

        if reliability < self.cfg.min_reliability_to_write:
            return False

        src = self.get_or_create_node(src_label)
        dst = self.get_or_create_node(dst_label)

        multiplier = self.cfg.confirmation_bonus if confirmed else 1.0
        delta = self.cfg.update_rate * confidence * reliability * evidence * multiplier

        key = (src, dst, relation)

        if key not in self.edges:
            self.edges[key] = GraphEdge(
                src=src,
                dst=dst,
                weight=float(delta),
                relation=relation,
                confidence=confidence,
                reliability=reliability,
                metadata=metadata or {},
            )
        else:
            edge = self.edges[key]
            edge.weight = float(edge.weight + delta)
            edge.confidence = float(max(edge.confidence, confidence))
            edge.reliability = float(max(edge.reliability, reliability))
            edge.evidence_count += 1
            edge.last_updated_at = now_unix()
            if metadata:
                edge.metadata.update(metadata)

        self.write_accepts += 1

        if len(self.edges) > self.cfg.max_edges:
            self.prune_edges(force_to_max=True)

        return True

    def decay_edges(self) -> None:
        for edge in self.edges.values():
            edge.weight *= self.cfg.decay

    def prune_edges(self, force_to_max: bool = False) -> int:
        before = len(self.edges)
        self.edges = {
            k: e for k, e in self.edges.items()
            if e.weight >= self.cfg.prune_threshold
        }

        if force_to_max and len(self.edges) > self.cfg.max_edges:
            sorted_items = sorted(self.edges.items(), key=lambda kv: kv[1].weight, reverse=True)
            self.edges = dict(sorted_items[:self.cfg.max_edges])

        pruned = before - len(self.edges)
        self.pruned_edges_total += pruned
        return pruned

    def stats(self) -> dict[str, Any]:
        weights = np.array([e.weight for e in self.edges.values()], dtype=np.float64)

        if len(weights) == 0:
            entropy = 0.0
            max_weight = 0.0
            mean_weight = 0.0
        else:
            probs = weights / weights.sum()
            entropy = float(-(probs * np.log(probs + 1e-12)).sum())
            max_weight = float(weights.max())
            mean_weight = float(weights.mean())

        n = len(self.nodes)
        max_possible = max(n * (n - 1), 1)

        return {
            "num_nodes": len(self.nodes),
            "num_edges": len(self.edges),
            "density": len(self.edges) / max_possible,
            "edge_entropy": entropy,
            "edge_weight_mean": mean_weight,
            "edge_weight_max": max_weight,
            "write_attempts": self.write_attempts,
            "write_accepts": self.write_accepts,
            "write_accept_rate": self.write_accepts / max(self.write_attempts, 1),
            "pruned_edges_total": self.pruned_edges_total,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "cfg": asdict(self.cfg),
            "nodes": [asdict(n) for n in self.nodes.values()],
            "edges": [asdict(e) for e in self.edges.values()],
            "next_node_id": self.next_node_id,
            "write_attempts": self.write_attempts,
            "write_accepts": self.write_accepts,
            "pruned_edges_total": self.pruned_edges_total,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DynamicGraphMemory":
        obj = cls(GraphUpdateConfig(**payload["cfg"]))
        obj.nodes = {int(n["node_id"]): GraphNode(**n) for n in payload["nodes"]}
        obj.label_to_id = {n.label.strip().lower(): n.node_id for n in obj.nodes.values()}
        obj.edges = {
            (int(e["src"]), int(e["dst"]), e["relation"]): GraphEdge(**e)
            for e in payload["edges"]
        }
        obj.next_node_id = int(payload.get("next_node_id", len(obj.nodes)))
        obj.write_attempts = int(payload.get("write_attempts", 0))
        obj.write_accepts = int(payload.get("write_accepts", 0))
        obj.pruned_edges_total = int(payload.get("pruned_edges_total", 0))
        return obj

    def save(self, path: Path) -> Path:
        return atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> "DynamicGraphMemory":
        return cls.from_dict(load_json(path))
