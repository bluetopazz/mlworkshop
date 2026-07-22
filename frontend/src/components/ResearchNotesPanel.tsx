"use client";

import { useState } from "react";

type ResearchNote = {
  id: string;
  timestamp: string;
  title: string;
  hypothesis: string;
  observation: string;
  failure: string;
  followUp: string;
  tags: string[];
  promptCategory: string;
  targetType: string;
  targetId: string;
};

export function ResearchNotesPanel({ initialNotes }: { initialNotes: ResearchNote[] }) {
  const [notes, setNotes] = useState<ResearchNote[]>(initialNotes);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [form, setForm] = useState({
    title: "",
    hypothesis: "",
    observation: "",
    failure: "",
    followUp: "",
    tags: "research",
    promptCategory: "general",
    targetType: "general",
    targetId: "unattached",
  });

  async function submitNote() {
    setBusy(true);
    setMessage(null);
    try {
      const response = await fetch("/api/research-notes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...form,
          tags: form.tags.split(",").map((tag) => tag.trim()).filter(Boolean),
        }),
      });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        setMessage(payload.error ?? "Failed to save note.");
        return;
      }
      setNotes((prev) => [payload.result as ResearchNote, ...prev]);
      setForm({
        title: "",
        hypothesis: "",
        observation: "",
        failure: "",
        followUp: "",
        tags: "research",
        promptCategory: "general",
        targetType: "general",
        targetId: "unattached",
      });
      setMessage("Research note saved.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel">
      <header className="panelHeader">
        <div>
          <p className="eyebrow">RESEARCH MEMORY</p>
          <h2>Research Notes Layer</h2>
          <p className="subtitle">Attach observations, failures, and follow-ups to traces, models, runs, or suite investigations.</p>
        </div>
        <span className="statusPill">{notes.length} NOTES</span>
      </header>

      <div className="twoColumn">
        <article className="modelCard">
          <p className="micro">Add note</p>
          <input className="evalTextInput" placeholder="Title" value={form.title} onChange={(event) => setForm((prev) => ({ ...prev, title: event.target.value }))} />
          <textarea value={form.hypothesis} onChange={(event) => setForm((prev) => ({ ...prev, hypothesis: event.target.value }))} rows={3} placeholder="Hypothesis" />
          <textarea value={form.observation} onChange={(event) => setForm((prev) => ({ ...prev, observation: event.target.value }))} rows={3} placeholder="Observation" />
          <textarea value={form.failure} onChange={(event) => setForm((prev) => ({ ...prev, failure: event.target.value }))} rows={2} placeholder="Failure or caveat" />
          <textarea value={form.followUp} onChange={(event) => setForm((prev) => ({ ...prev, followUp: event.target.value }))} rows={2} placeholder="Follow-up" />
          <input className="evalTextInput" placeholder="Tags, comma-separated" value={form.tags} onChange={(event) => setForm((prev) => ({ ...prev, tags: event.target.value }))} />
          <div className="twoColumn compactSplit">
            <input className="evalTextInput" placeholder="Prompt category" value={form.promptCategory} onChange={(event) => setForm((prev) => ({ ...prev, promptCategory: event.target.value }))} />
            <input className="evalTextInput" placeholder="Target type" value={form.targetType} onChange={(event) => setForm((prev) => ({ ...prev, targetType: event.target.value }))} />
          </div>
          <input className="evalTextInput" placeholder="Target id" value={form.targetId} onChange={(event) => setForm((prev) => ({ ...prev, targetId: event.target.value }))} />
          <div className="evalButtonRow">
            <button type="button" disabled={busy} onClick={submitNote}>{busy ? "Saving..." : "Save note"}</button>
          </div>
          {message ? <p className="mutedLine">{message}</p> : null}
        </article>
        <article className="modelCard">
          <p className="micro">Recent notes</p>
          {notes.length === 0 ? <div className="emptyChart">No notes saved yet.</div> : (
            <div className="evalResultList">
              {notes.slice(0, 10).map((note) => (
                <article className="evalResultCard" key={note.id}>
                  <div className="cardTop">
                    <div>
                      <p className="micro">{note.promptCategory}</p>
                      <h3>{note.title}</h3>
                    </div>
                    <span className="badge model-warn">{note.targetType}</span>
                  </div>
                  <p className="mutedLine">{note.observation || note.hypothesis || "No summary."}</p>
                  <dl className="compactDetails">
                    <div><dt>Target</dt><dd>{note.targetId}</dd></div>
                    <div><dt>Tags</dt><dd>{note.tags.join(", ")}</dd></div>
                    <div><dt>Time</dt><dd>{note.timestamp}</dd></div>
                  </dl>
                </article>
              ))}
            </div>
          )}
        </article>
      </div>
    </section>
  );
}
