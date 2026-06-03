import { runModelEvalAction } from "@/lib/modelEvalApi";

export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const body = await request.json().catch(() => ({}));
  const payload = await runModelEvalAction("sentence-suite", body);
  return Response.json(payload, { status: payload.ok ? 200 : 500 });
}
