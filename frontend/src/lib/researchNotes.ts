import fs from "node:fs";
import path from "node:path";

function resolveRepoRoot() {
  const cwd = process.cwd();
  return fs.existsSync(path.join(cwd, "artifacts"))
    ? cwd
    : path.resolve(cwd, "..");
}

const repoRoot = resolveRepoRoot();
const notesDir = path.join(repoRoot, "artifacts", "research_notes");
const notesPath = path.join(notesDir, "notes.json");

export type ResearchNote = {
  id: string;
  timestamp: string;
  title: string;
  hypothesis: string;
  observation: string;
  failure: string;
  followUp: string;
  tags: string[];
  promptCategory: string;
  targetType: "trace" | "model" | "run" | "suite" | "general";
  targetId: string;
};

export type ResearchNoteInput = Omit<ResearchNote, "id" | "timestamp">;

function ensureNotesDir() {
  fs.mkdirSync(notesDir, { recursive: true });
}

function defaultNotes() {
  return { notes: [] as ResearchNote[] };
}

export function getResearchNotes() {
  if (!fs.existsSync(notesPath)) return defaultNotes();
  try {
    const payload = JSON.parse(fs.readFileSync(notesPath, "utf8")) as { notes?: ResearchNote[] };
    return {
      notes: Array.isArray(payload.notes) ? payload.notes : [],
    };
  } catch {
    return defaultNotes();
  }
}

export function saveResearchNote(input: ResearchNoteInput) {
  ensureNotesDir();
  const payload = getResearchNotes();
  const note: ResearchNote = {
    id: `note-${Date.now()}`,
    timestamp: new Date().toISOString(),
    title: input.title.trim(),
    hypothesis: input.hypothesis.trim(),
    observation: input.observation.trim(),
    failure: input.failure.trim(),
    followUp: input.followUp.trim(),
    tags: input.tags,
    promptCategory: input.promptCategory.trim(),
    targetType: input.targetType,
    targetId: input.targetId.trim(),
  };
  payload.notes.unshift(note);
  fs.writeFileSync(notesPath, JSON.stringify(payload, null, 2));
  return note;
}
