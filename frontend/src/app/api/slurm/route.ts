import { cancelJob, listSlurmTemplates, queryJobStatus, readJobLogs, renderJobTemplate, submitJobTemplate } from "@/lib/slurmJobs";
import { authorizeLocalMutation } from "@/lib/localMutation";

export const dynamic = "force-dynamic";

export async function GET() {
  return Response.json({ ok: true, templates: listSlurmTemplates() }, { status: 200 });
}

export async function POST(request: Request) {
  const denied = authorizeLocalMutation(request);
  if (denied) return denied;
  const body = await request.json().catch(() => ({}));
  const action = typeof body.action === "string" ? body.action : "";
  const templateId = typeof body.templateId === "string" ? body.templateId : "";
  const jobId = typeof body.jobId === "string" ? body.jobId : "";
  const resources = {
    gpuCount: body.gpuCount,
    memoryGb: body.memoryGb,
    timeLimit: body.timeLimit,
    cpus: body.cpus,
    partition: body.partition,
    jobName: body.jobName,
    environmentName: body.environmentName,
  };

  if (action === "render") {
    const payload = renderJobTemplate(templateId, resources);
    return Response.json(payload, { status: payload.ok ? 200 : 400 });
  }
  if (action === "submit") {
    const payload = submitJobTemplate(templateId, resources);
    return Response.json(payload, { status: payload.ok ? 200 : 500 });
  }
  if (action === "status") {
    const payload = queryJobStatus(jobId);
    return Response.json(payload, { status: payload.ok ? 200 : 500 });
  }
  if (action === "logs") {
    const payload = readJobLogs(jobId);
    return Response.json(payload, { status: payload.ok ? 200 : 404 });
  }
  if (action === "cancel") {
    const payload = cancelJob(jobId, Boolean(body.allowCancel));
    return Response.json(payload, { status: payload.ok ? 200 : 400 });
  }
  return Response.json({ ok: false, error: "Unknown action." }, { status: 400 });
}
