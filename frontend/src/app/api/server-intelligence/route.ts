import { getServerIntelligenceSummary } from "@/lib/serverIntelligence";

export const dynamic = "force-dynamic";

export async function GET() {
  const payload = await getServerIntelligenceSummary();
  return Response.json({ ok: true, result: payload }, { status: 200 });
}
