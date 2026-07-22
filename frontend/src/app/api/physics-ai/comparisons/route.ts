import { createPhysicsComparison, getPhysicsComparison, listPhysicsComparisons } from "@/lib/physicsAi";
import { authorizeLocalMutation } from "@/lib/localMutation";

export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  const url = new URL(request.url);
  const comparisonId = url.searchParams.get("comparisonId");
  if (comparisonId) {
    const result = getPhysicsComparison(comparisonId);
    return result
      ? Response.json({ ok: true, result }, { status: 200 })
      : Response.json({ ok: false, error: "Comparison not found" }, { status: 404 });
  }
  return Response.json({ ok: true, result: listPhysicsComparisons() }, { status: 200 });
}

export async function POST(request: Request) {
  const denied = authorizeLocalMutation(request);
  if (denied) return denied;
  const payload = await request.json() as {
    datasetId?: string;
    primaryRunId?: string;
    secondaryRunId?: string;
    tertiaryRunId?: string | null;
  };
  if (!payload.datasetId || !payload.primaryRunId || !payload.secondaryRunId) {
    return Response.json({ ok: false, error: "datasetId, primaryRunId, and secondaryRunId are required" }, { status: 400 });
  }
  try {
    const result = createPhysicsComparison(payload.datasetId, payload.primaryRunId, payload.secondaryRunId, payload.tertiaryRunId);
    return Response.json({ ok: true, result }, { status: 200 });
  } catch (error) {
    return Response.json({ ok: false, error: error instanceof Error ? error.message : "Comparison failed" }, { status: 500 });
  }
}
