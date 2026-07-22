from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SinfoRow:
    partition: str
    availability: str
    nodes: int | None
    gres: str
    memory_mb: int | None
    time_limit: str
    node_list: str


@dataclass
class SqueueRow:
    job_id: str
    state: str
    partition: str
    elapsed: str
    reason: str
    node_list: str
    job_name: str


def parse_sinfo_output(text: str) -> list[SinfoRow]:
    rows: list[SinfoRow] = []
    for line in text.splitlines()[1:]:
        raw = line.strip()
        if not raw:
            continue
        parts = raw.split("|")
        if len(parts) < 7:
            continue
        partition, availability, nodes, gres, memory_mb, time_limit, node_list = parts[:7]
        rows.append(
            SinfoRow(
                partition=partition,
                availability=availability,
                nodes=int(nodes) if nodes.isdigit() else None,
                gres=gres,
                memory_mb=int(memory_mb) if memory_mb.isdigit() else None,
                time_limit=time_limit,
                node_list=node_list,
            )
        )
    return rows


def parse_squeue_output(text: str) -> list[SqueueRow]:
    rows: list[SqueueRow] = []
    for line in text.splitlines()[1:]:
        raw = line.strip()
        if not raw:
            continue
        parts = raw.split("|")
        if len(parts) < 7:
            continue
        rows.append(
            SqueueRow(
                job_id=parts[0],
                state=parts[1],
                partition=parts[2],
                elapsed=parts[3],
                reason=parts[4],
                node_list=parts[5],
                job_name=parts[6],
            )
        )
    return rows
