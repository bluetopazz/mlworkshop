import { getResearchStreamSummary } from "@/lib/researchStreams";

export const dynamic = "force-dynamic";

export function GET() {
  return Response.json(getResearchStreamSummary());
}
