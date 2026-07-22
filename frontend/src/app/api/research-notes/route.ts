import { getResearchNotes, saveResearchNote } from "@/lib/researchNotes";
import { authorizeLocalMutation } from "@/lib/localMutation";

export const dynamic = "force-dynamic";

export async function GET() {
  return Response.json({ ok: true, result: getResearchNotes() }, { status: 200 });
}

export async function POST(request: Request) {
  const denied = authorizeLocalMutation(request);
  if (denied) return denied;
  const body = await request.json().catch(() => ({}));
  const payload = {
    title: typeof body.title === "string" ? body.title : "",
    hypothesis: typeof body.hypothesis === "string" ? body.hypothesis : "",
    observation: typeof body.observation === "string" ? body.observation : "",
    failure: typeof body.failure === "string" ? body.failure : "",
    followUp: typeof body.followUp === "string" ? body.followUp : "",
    tags: Array.isArray(body.tags) ? body.tags.filter((item: unknown): item is string => typeof item === "string") : [],
    promptCategory: typeof body.promptCategory === "string" ? body.promptCategory : "general",
    targetType: typeof body.targetType === "string" ? body.targetType : "general",
    targetId: typeof body.targetId === "string" ? body.targetId : "unattached",
  };
  if (!payload.title.trim()) {
    return Response.json({ ok: false, error: "title is required" }, { status: 400 });
  }
  const note = saveResearchNote(payload as Parameters<typeof saveResearchNote>[0]);
  return Response.json({ ok: true, result: note }, { status: 200 });
}
