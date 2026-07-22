import { getStatusPayload } from "@/lib/modelEvalGateway";

export const dynamic = "force-dynamic";

export async function GET() {
  const payload = await getStatusPayload();
  return Response.json(payload, { status: 200 });
}
