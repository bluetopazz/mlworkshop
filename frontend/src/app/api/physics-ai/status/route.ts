import { getPhysicsStatusResponse } from "@/lib/physicsAi";

export const dynamic = "force-dynamic";

export async function GET() {
  return Response.json({ ok: true, result: getPhysicsStatusResponse() }, { status: 200 });
}
