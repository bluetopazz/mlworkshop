import { listPhysicsArchitectures } from "@/lib/physicsAi";

export const dynamic = "force-dynamic";

export async function GET() {
  return Response.json({ ok: true, result: listPhysicsArchitectures() }, { status: 200 });
}
