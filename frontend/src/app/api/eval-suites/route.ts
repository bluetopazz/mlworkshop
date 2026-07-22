import { getEvalSuiteSummary } from "@/lib/evalSuites";

export const dynamic = "force-dynamic";

export async function GET() {
  return Response.json({ ok: true, result: getEvalSuiteSummary() }, { status: 200 });
}
