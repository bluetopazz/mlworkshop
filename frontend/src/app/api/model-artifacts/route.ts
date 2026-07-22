import { getModelArtifactSummary } from "@/lib/modelArtifacts";

export const dynamic = "force-dynamic";

export function GET() {
  return Response.json({ ok: true, result: getModelArtifactSummary() }, { status: 200 });
}
