import { getModelArtifactSummary } from "@/lib/modelArtifacts";

export const dynamic = "force-dynamic";

export function GET() {
  return Response.json(getModelArtifactSummary());
}
