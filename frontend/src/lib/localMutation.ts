import { timingSafeEqual } from "node:crypto";

export function authorizeLocalMutation(request: Request): Response | null {
  const expected = process.env.MLWORKSHOP_LOCAL_MUTATION_TOKEN;
  const provided = request.headers.get("authorization")?.replace(/^Bearer\s+/i, "");
  if (!expected || !provided) {
    return Response.json(
      { ok: false, error: "This console is read-only. Local mutation is not configured." },
      { status: 403 },
    );
  }
  const expectedBytes = Buffer.from(expected);
  const providedBytes = Buffer.from(provided);
  if (expectedBytes.length !== providedBytes.length || !timingSafeEqual(expectedBytes, providedBytes)) {
    return Response.json({ ok: false, error: "Unauthorized mutation request." }, { status: 401 });
  }
  return null;
}
