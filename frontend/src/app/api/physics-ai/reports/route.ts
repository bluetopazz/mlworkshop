import { listPhysicsReports } from "@/lib/physicsAi";

export const dynamic = "force-dynamic";

export async function GET() {
  return Response.json({ ok: true, result: listPhysicsReports() }, { status: 200 });
}
