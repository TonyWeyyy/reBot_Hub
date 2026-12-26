import { useState } from "react";
import type { AgentExtras, HubStateSnapshot, ReBotClient } from "@rebot/protocol-sdk";

export function TargetPicker({extra, snapshot, choose}: {
  extra: AgentExtras; snapshot: HubStateSnapshot | null; choose: (prompt: string) => void;
}) {
  const [selection, select] = useState<number>();
  if (!extra.candidates?.length) return null;
  return <section className="rb-choice-card" aria-label="从当前画面选择目标">
    <strong>核对目标 · 选择后填入输入栏</strong>
    <div className="rb-choice-grid">
      {extra.candidates.map(obj => {
        const live = snapshot?.detected_objects?.find(o => o.obj_id === obj.id);
        const valid =
          live &&
          live.label === obj.label &&
          live.color_tag === obj.color &&
          Math.hypot(
            live.position_base_m[0] - obj.position[0],
            live.position_base_m[1] - obj.position[1],
            live.position_base_m[2] - obj.position[2]
          ) <= 0.02;
        return <button type="button" key={obj.id} disabled={!valid} aria-pressed={selection === obj.id}
          onClick={() => {
            select(obj.id);
            choose("#" + obj.id + " " + (extra.instruction || "抓取").replace(/#\d+/g, "").trim());
          }}>
          {obj.thumb && <img alt="" src={"data:image/jpeg;base64," + obj.thumb} />}
          <span>#{obj.id} · {obj.label}</span>
          <small>{valid ? (obj.color === "unknown" ? "颜色未知" : obj.color) : "已失效，请重新识别"}</small>
        </button>;
      })}
    </div>
  </section>;
}

type Timeline = Awaited<ReturnType<ReBotClient["getMcapTimeline"]>>;

export function RecordingEvents({timeline, seek}: { timeline: Timeline; seek: (t: number) => void }) {
  const [faults, setFaults] = useState(false);
  const events = timeline.events.filter(e => !faults || e.error || /fail|cancel|abort|error|fault|stop/i.test(String(e.status) + " " + String(e.type)));
  const download = () => {
    const {file_id, profile_id, duration_s, topics, total_messages} = timeline;
    const content = JSON.stringify({file_id, profile_id, duration_s, topics, total_messages, events,
      filter: faults ? "faults" : "all"}, null, 2);
    const url = URL.createObjectURL(new Blob([content], {type:"application/json"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = file_id + ".diagnostics.json";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 5000);
  };
  return <section className="rb-choice-card">
    <div className="rb-row" style={{flexWrap:"wrap"}}>
      <strong>录制回放 · {timeline.profile_id}</strong>
      <span>{timeline.topics["/camera/depth/metric"] ? "含深度通道" : "无深度通道"}</span>
      <label><input type="checkbox" checked={faults} onChange={e => setFaults(e.target.checked)} /> 仅异常和中止</label>
      <button type="button" className="rb-btn" onClick={download}>导出诊断记录</button>
    </div>
    {events.length ? <div className="rb-recorded-events">
      {events.map((event,i) => <button key={i} onClick={() => seek(Number(event.t_rel_s))}>
        <time>{Number(event.t_rel_s).toFixed(2)} s</time>
        <span>{String(event.run_id || "未关联")}</span>
        <span>{String(event.current_node_id || event.type || "任务")}</span>
        <span>{String(event.status || "未知")}</span>
      </button>)}
    </div> : <span className="rb-muted">{faults ? "筛选结果为空" : "录制中没有任务事件"}</span>}
  </section>;
}
