import type { ServerIntelligenceSummary } from "@/lib/serverIntelligence";

export type HpcRecommendation = {
  posture: "green" | "amber" | "red";
  headline: string;
  detail: string;
};

export function getHpcRecommendations(intel: ServerIntelligenceSummary) {
  const recommendations: HpcRecommendation[] = [];
  const activeGpuJobs = intel.clusterInventory.activeGpuJobs;
  const queuedGpuJobs = intel.clusterInventory.queuedGpuJobs;
  const totalKnownGpus = intel.clusterInventory.totalKnownGpus;

  if (intel.modelServer.health === "healthy" && intel.modelServer.reachable) {
    recommendations.push({
      posture: "green",
      headline: "Model server healthy",
      detail: `Live runtime on ${intel.modelServer.node ?? "unknown node"} is serving ${intel.modelServer.gpu ?? "GPU-backed"} inference.`,
    });
  } else if (intel.modelServer.status === "running" && !intel.modelServer.reachable) {
    recommendations.push({
      posture: "amber",
      headline: "Runtime recorded but unreachable",
      detail: "The Slurm job exists, but the Next control host cannot reach the model server directly. Expect artifact fallback until network reachability is fixed.",
    });
  } else {
    recommendations.push({
      posture: "amber",
      headline: "Model server not healthy",
      detail: "Render or submit the persistent model-server Slurm template before relying on live evaluation.",
    });
  }

  if (totalKnownGpus > 0 && activeGpuJobs < totalKnownGpus) {
    recommendations.push({
      posture: queuedGpuJobs > 2 ? "amber" : "green",
      headline: queuedGpuJobs > 2 ? "Queue pressure moderate" : "Cluster looks available",
      detail: `${activeGpuJobs}/${totalKnownGpus} known GPUs occupied, ${queuedGpuJobs} GPU jobs queued.`,
    });
  } else if (totalKnownGpus > 0) {
    recommendations.push({
      posture: "red",
      headline: "Cluster pressure high",
      detail: `All ${totalKnownGpus} known GPUs appear occupied. Expect wait time for new jobs.`,
    });
  }

  if (intel.modelServer.queueDepth !== null && intel.modelServer.queueDepth > 1) {
    recommendations.push({
      posture: "amber",
      headline: "Inference queue building",
      detail: `Queue depth is ${intel.modelServer.queueDepth}. Prefer bounded eval jobs if latency matters.`,
    });
  }

  return recommendations;
}
