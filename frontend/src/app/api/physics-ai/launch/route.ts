import { launchPhysicsRun, renderPhysicsLaunch } from "@/lib/physicsAi";
import { authorizeLocalMutation } from "@/lib/localMutation";

export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  const denied = authorizeLocalMutation(request);
  if (denied) return denied;
  const payload = await request.json() as {
    experimentId?: string;
    renderOnly?: boolean;
    resourcePreset?: string;
    experimentMode?: string;
    resourceOverrides?: Record<string, unknown>;
  };
  if (!payload.experimentId) {
    return Response.json({ ok: false, error: "experimentId is required" }, { status: 400 });
  }
  try {
    const options = {
      resourcePreset: payload.resourcePreset,
      experimentMode: payload.experimentMode,
      resourceOverrides: payload.resourceOverrides,
    };
    const preview = renderPhysicsLaunch(payload.experimentId, options);
    if (payload.renderOnly) {
      return Response.json({ ok: true, result: preview }, { status: 200 });
    }
    const result = launchPhysicsRun(payload.experimentId, options);
    return Response.json({ ok: true, preview, result }, { status: 200 });
  } catch (error) {
    return Response.json({ ok: false, error: error instanceof Error ? error.message : "Launch failed" }, { status: 500 });
  }
}
