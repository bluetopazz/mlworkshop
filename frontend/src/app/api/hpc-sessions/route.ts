import { getHpcSessionSummary } from "@/lib/hpcSessions";

export const dynamic = "force-dynamic";

export async function GET() {
  const summary = await getHpcSessionSummary();
  return Response.json({ ok: true, summary }, { status: 200 });
}
