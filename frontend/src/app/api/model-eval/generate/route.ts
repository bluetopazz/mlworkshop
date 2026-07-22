import { runEvalRouteAction } from "@/lib/modelEvalGateway";

export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const body = await request.json().catch(() => ({}));
  const payload = await runEvalRouteAction("generate", body);
  return Response.json(payload, { status: payload.ok ? 200 : 500 });
}
