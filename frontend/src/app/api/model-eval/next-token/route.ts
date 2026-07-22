import { runEvalRouteAction } from "@/lib/modelEvalGateway";
import { authorizeLocalMutation } from "@/lib/localMutation";

export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const denied = authorizeLocalMutation(request);
  if (denied) return denied;
  const body = await request.json().catch(() => ({}));
  const payload = await runEvalRouteAction("next-token", body);
  return Response.json(payload, { status: payload.ok ? 200 : 500 });
}
