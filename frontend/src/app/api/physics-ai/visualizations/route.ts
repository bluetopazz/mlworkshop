import { getPhysicsRun, loadPhysicsTensorSlice, loadVisualizationPayload } from "@/lib/physicsAi";

export const dynamic = "force-dynamic";

export async function GET(request: Request) {
  const url = new URL(request.url);
  const runId = url.searchParams.get("runId");
  const artifactPath = url.searchParams.get("artifactPath");
  const tensorPath = url.searchParams.get("tensorPath");
  const datasetId = url.searchParams.get("datasetId");
  const field = url.searchParams.get("field");
  const plane = url.searchParams.get("plane");
  const depth = url.searchParams.get("depth");
  const vectorField = url.searchParams.get("vectorField");
  if (tensorPath && datasetId && field) {
    try {
      const result = loadPhysicsTensorSlice({
        tensorPath,
        datasetId,
        field,
        plane: plane ?? "xy",
        depth: depth === null ? null : Number(depth),
        vectorField,
      });
      return Response.json({ ok: true, result }, { status: 200 });
    } catch {
      return Response.json({ ok: false, error: "Tensor slice query failed" }, { status: 500 });
    }
  }
  if (artifactPath) {
    const result = loadVisualizationPayload(artifactPath);
    return result
      ? Response.json({ ok: true, result }, { status: 200 })
      : Response.json({ ok: false, error: "Visualization artifact not found" }, { status: 404 });
  }
  if (!runId) {
    return Response.json({ ok: false, error: "runId or artifactPath is required" }, { status: 400 });
  }
  const result = getPhysicsRun(runId);
  return result
    ? Response.json({ ok: true, result: result.visualizations }, { status: 200 })
    : Response.json({ ok: false, error: "Run not found" }, { status: 404 });
}
