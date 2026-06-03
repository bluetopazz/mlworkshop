import { runModelEvalAction } from "@/lib/modelEvalApi";

export const dynamic = "force-dynamic";

export async function GET() {
  const payload = await runModelEvalAction("status");
  return Response.json(payload, { status: payload.ok ? 200 : 500 });
}
