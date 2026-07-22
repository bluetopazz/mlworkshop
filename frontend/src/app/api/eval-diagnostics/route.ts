import { getDiagnosticsSummary } from "@/lib/evalDiagnostics";

export const dynamic = "force-dynamic";

export async function GET() {
  return Response.json({ ok: true, result: getDiagnosticsSummary() }, { status: 200 });
}
