import { getModelRegistry } from "@/lib/modelRegistry";

export const dynamic = "force-dynamic";

export async function GET() {
  return Response.json({ ok: true, result: getModelRegistry() }, { status: 200 });
}
