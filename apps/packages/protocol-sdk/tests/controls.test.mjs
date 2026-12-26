// Run with Node 22+. Delayed responses are resolved by the test, never by a gateway.
import assert from "node:assert/strict";
import test from "node:test";
import { ReBotClient } from "../src/client.ts";

function fixture(t) {
  const calls = [];
  t.mock.method(globalThis, "fetch", (path, options) => new Promise((resolve) => {
    calls.push({
      path, ...JSON.parse(options.body), keepalive: options.keepalive,
      reply: (value) => resolve(Response.json(value)),
    });
  }));
  return { client: new ReBotClient(), calls };
}

async function synced(t) {
  const {client, calls} = fixture(t);
  const sync = client.twinOperator("sync");
  calls.shift().reply({ok: true, session: "first"});
  await sync;
  return {client, calls};
}

test("one heartbeat in flight, release overtakes both queues and stale replies", async (t) => {
  const {client, calls} = await synced(t);
  const preview = client.twinOperator("preview", {gripper_deg: 180});
  const pending = client.twinOperator("preview", {gripper_deg: 190});
  const pulses = Array.from({length: 30}, () => client.twinOperator("pulse"));
  const release = client.twinOperator("release");
  assert.deepEqual(calls.map(c => c.action), ["preview", "pulse", "release"]);
  assert.equal(calls[2].keepalive, true);
  calls[2].reply({ok: true});
  await release;
  calls[1].reply({ok: false, error: "已失效"});
  calls[0].reply({ok: false, error: "已失效"});
  await Promise.all([preview, pending, ...pulses]);
  assert.equal(client.twinOwner, true);
  assert.equal(calls.length, 3);
});

test("fault retains its cause and clears ownership and pending previews", async (t) => {
  const {client, calls} = await synced(t);
  const preview = client.twinOperator("preview");
  const pending = assert.rejects(client.twinOperator("preview"), /已清除/);
  const pulse = assert.rejects(client.twinOperator("pulse"), /双指采样不同步/);
  calls[1].reply({ok: false, session_ended: true, error: "双指采样不同步，请重新同步"});
  await Promise.all([pending, pulse]);
  calls[0].reply({ok: true, session: "stale"});
  await preview;
  assert.equal(client.twinOwner, false);
  assert.equal(calls.length, 2);
});

test("page leave drops ownership while a heartbeat is delayed", async (t) => {
  const {client, calls} = await synced(t);
  const pulse = client.twinOperator("pulse");
  const leave = client.twinOperator("leave");
  assert.equal(client.twinOwner, false);
  assert.equal(calls[1].token, "first");
  assert.equal(calls[1].keepalive, true);
  calls[1].reply({ok: true});
  calls[0].reply({ok: true, session: "first"});
  await Promise.all([leave, pulse]);
  assert.equal(client.twinOwner, false);
});

test("visual grasp and skill buttons send the explicit open action", async (t) => {
  const {client, calls} = fixture(t);
  const request = client.openGripper();
  assert.equal(calls[0].path, "/api/robot/gripper");
  assert.equal(calls[0].action, "open");
  calls[0].reply({ok: true, target_deg: 285, measured_deg: 284.9});
  assert.equal((await request).measured_deg, 284.9);
});

function operatorFixture(t, review) {
  const calls = [];
  globalThis.window = Object.assign(new EventTarget(), {setInterval, clearInterval});
  globalThis.document = Object.assign(new EventTarget(), {hidden: false});
  const client = new ReBotClient();
  const uninstall = review && client.installOperator(review);
  t.after(() => { uninstall?.(); delete globalThis.window; delete globalThis.document; });
  t.mock.method(globalThis, "fetch", async (path, options) => {
    calls.push({path, ...options});
    const local = options.headers["X-ReBot-Client"] === "desktop";
    if (!path.startsWith("/api/motion/") && !options.headers["X-ReBot-Approval"]) {
      return Response.json({detail:{local, proposal:{path: path.split("?")[0].slice(5),
        query: path.split("?")[1], body: JSON.parse(options.body || "{}"), approval_id: "one",
        continuous: path.includes("/twin/") ? "twin" : ""}}}, {status: 428});
    }
    return Response.json({ok:true});
  });
  return {calls, client};
}

test("remote proposal never acknowledges a run or retries with approval", async t => {
  const {calls, client} = operatorFixture(t);
  await assert.rejects(client.approveGraph("a", "REAL_AUTO"), /真机尚未执行/);
  assert.equal(calls.length, 1);
});

test("local confirmation retains exact action, query and session", async t => {
  const {calls, client} = operatorFixture(t, async () => true);
  await client.robotCommand("safe_home", {disable_on_done: true});
  assert.equal(calls.length, 2);
  assert.equal(calls[0].path, calls[1].path);
  assert.equal(calls[0].headers["X-ReBot-Session"], calls[1].headers["X-ReBot-Session"]);
  assert.equal(calls[1].headers["X-ReBot-Approval"], "one");
});

test("focus loss invalidates a pending review even if confirmed later", async t => {
  const {calls, client} = operatorFixture(t, async () => {
    window.dispatchEvent(new Event("blur"));
    return true;
  });
  await assert.rejects(client.robotCommand("enable"), /未放行/);
  assert.equal(calls.at(-1).path, "/api/motion/reject/one");
});

test("continuous control releases exactly once when page leaves", async t => {
  const {calls, client} = operatorFixture(t, async () => true);
  await client.authorizeTwin();
  assert.equal(client.twinAuthorized, true);
  window.dispatchEvent(new Event("blur"));
  window.dispatchEvent(new Event("pagehide"));
  assert.equal(client.twinAuthorized, false);
  assert.equal(calls.filter(c=>c.path === "/api/motion/session/release").length, 1);
});

test("palm tracking continuous session survives window blur and releases on pagehide", async t => {
  const calls = [];
  globalThis.window = Object.assign(new EventTarget(), {setInterval, clearInterval});
  globalThis.document = Object.assign(new EventTarget(), {hidden: false});
  const client = new ReBotClient();
  const uninstall = client.installOperator(async () => true);
  t.after(() => { uninstall(); delete globalThis.window; delete globalThis.document; });
  t.mock.method(globalThis, "fetch", async (path, options) => {
    calls.push({path, ...options});
    if (!path.startsWith("/api/motion/") && !options.headers["X-ReBot-Approval"]) {
      return Response.json({detail:{local:true, proposal:{path: "palm_follow/start",
        query: "", body: {}, approval_id: "palm-1", continuous: "palm"}}}, {status: 428});
    }
    return Response.json({ok:true});
  });
  await client.startPalmFollowV14({ cam_id: "wrist_rgbd", virtual_preview: false });
  window.dispatchEvent(new Event("blur"));
  assert.equal(calls.filter(c=>c.path === "/api/motion/session/release").length, 0);
  window.dispatchEvent(new Event("pagehide"));
  assert.equal(calls.filter(c=>c.path === "/api/motion/session/release").length, 1);
});
