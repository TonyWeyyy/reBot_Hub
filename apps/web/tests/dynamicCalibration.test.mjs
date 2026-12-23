import assert from "node:assert/strict";
import { test } from "node:test";
import { completedDynamicStep } from "../src/utils/dynamicCalibration.ts";

const pending = { id: "new", previous: "old", key: "assembly" };
const graph = (status, output, nodeStatus = status) => ({
  run_id: "new", status, nodes: { dynamic_sdp_sysid: { status: nodeStatus, output } },
});
const half = { phase: "half_speed_test", half_speed_passed: true };
const step = (run, key = "assembly", locked = false) => completedDynamicStep(pending, key, locked, run);

test("submission, approval and old snapshots never unlock collection", () => {
  assert.equal(step({run_id: "old"}), null);
  for (const status of ["running", "paused"]) assert.equal(step(graph(status, half)), null);
  assert.equal(step({run_id: "unexpected"}), 0);
});
test("only committed success advances the matching phase", () => {
  assert.equal(step(graph("succeeded", {phase: "preflight", preflight_report: {ok: true}})), 1);
  assert.equal(step(graph("succeeded", half)), 2);
  assert.equal(step(graph("succeeded", {...half, half_speed_passed: false})), 0);
});
test("failure, cancellation, safety lock and configuration changes revoke progress", () => {
  for (const status of ["failed", "cancelled"]) {
    assert.equal(step(graph(status, half, "succeeded")), 0);
    assert.equal(step(graph("succeeded", half, status)), 0);
  }
  assert.equal(step(graph("succeeded", half), "new assembly"), 0);
  assert.equal(step(graph("succeeded", half), "assembly", true), 0);
});
