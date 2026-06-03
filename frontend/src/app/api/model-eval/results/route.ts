import { runModelEvalAction } from "@/lib/modelEvalApi";

export const dynamic = "force-dynamic";

export async function GET() {
  const payload = await runModelEvalAction("list", { limit: 80 });
  return Response.json(payload, { status: payload.ok ? 200 : 500 });
}

export async function POST(request: Request) {
  const body = await request.json().catch(() => ({}));
  const payload = await runModelEvalAction("save", body);
  return Response.json(payload, { status: payload.ok ? 200 : 500 });
}
