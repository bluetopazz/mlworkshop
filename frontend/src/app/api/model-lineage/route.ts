import { getModelLineage } from "@/lib/modelLineage";

export const dynamic = "force-dynamic";

export async function GET() {
  return Response.json({ ok: true, result: getModelLineage() }, { status: 200 });
}
