import type { GraphRunState } from "@rebot/protocol-sdk";

export type DynamicRun = { id: string; previous?: string; key: string };

// null means the observed graph is still pending, 0 revokes all progress.
export function completedDynamicStep(
  pending: DynamicRun, key: string, locked: boolean, run?: GraphRunState | null,
): 0 | 1 | 2 | null {
  if (locked || pending.key !== key || !pending.id) return 0;
  if (!run || run.run_id === pending.previous) return null;
  if (run.run_id !== pending.id) return 0;
  if (["running", "paused"].includes(run.status)) return null;
  const node = run.nodes?.dynamic_sdp_sysid;
  if (run.status !== "succeeded" || node?.status !== "succeeded") return 0;
  const out = node.output;
  const report = out?.preflight_report as {ok?: boolean} | undefined;
  if (out?.phase === "preflight" && report?.ok === true) return 1;
  if (out?.phase === "half_speed_test" && out.half_speed_passed === true) return 2;
  return 0;
}
