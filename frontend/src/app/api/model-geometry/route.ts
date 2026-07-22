import { getGeometryArtifact } from "@/lib/modelGeometry";

export const dynamic = "force-dynamic";

export async function GET() {
  return Response.json({ ok: true, result: getGeometryArtifact() }, { status: 200 });
}
