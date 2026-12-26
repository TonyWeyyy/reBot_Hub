import type { HandEyeSessionState, UICardSchema } from "./types";

export function operatorGuide(card: UICardSchema, he?: HandEyeSessionState,
  progress?: Record<string,unknown>, incident?: string): string {
  const kind = card.card_type;
  const value = (name: string) => card.fields.find(f=>f.name===name)?.value;
  if (card.actions.some(a=>a.startsWith("handeye_")) && he?.active) {
    if (he.auto_running || he.auto_progress?.status==="failed") return he.auto_progress?.message || "请查看标定进度。";
    if (he.mode==="eye_to_hand" && he.intrinsics_ready===false) return "固定外部相机，将标记板刚性固定到末端。先在标定中心完成棋盘格标定或导入匹配的内参。";
    if (he.workflow_mode==="manual") return "每次改变高度和手腕倾角，等同一标记完整可见、机械臂停稳再采样。建议采集 8 组。";
    if (he.anchor_previewed) return "请核对数字孪生中的去程和返回路径，确认净空并移开双手后再批准。";
    if (he.anchor_recorded) return "已记录起点，请点击「3D 预演」检查路径。";
    return he.drag_active ? "把同一标记移到画面中心，扶稳后点击「记录初始位置」。" :
      "确认标记板安装牢固，开启自由拖动。";
  }
  if (value("handover_mode")==="palm") return progress?.task==="handover" ?
    String(progress.message || "") : "先预演并核对物体和路径。等待抬升完成后再伸手，掌心向上。请轻托物体，等夹爪张开并撤离后再移走。";
  if (kind==="PanoramicScanCard") return "检查至少两个视点并预演。执行完成后，在「3D 数字孪生 → 场景建模 → 最近扫描」回看。灰格代表未观测区域。";
  if (kind==="EskfTrackCard") return "锁定单个目标，检查深度和遮挡。虚线为短时预测，重新搜索时请保持目标完整入镜。";
  if (kind==="VisualGraspCard" || value("controller")==="palm_follow_v14") {
    if (incident) {
      const recovery = /pressure|limit|slip|contact/.test(incident) ? "先承托物体，停止动作并检查夹持状态。" :
        /unverified|version/.test(incident) ? "请核对装配版本，完成空载归零和左右指核验。" :
        "请检查双指供电和串口，查看五联监控的故障前后采样。";
      return "最近触觉事件 " + incident + "。" + recovery;
    }
    return kind==="VisualGraspCard" ? "核对目标和开度，选择本次力控。先预演，确认路径净空后再抓取。" :
      "先低速预演。拇指与食指捏合控制开度，失去手掌时请暂停并重新对准。";
  }
  if (card.card_id.includes("tactile")) return "空载张爪并停稳后采集。只按提示侧指尖，先左后右。核验完成前请勿抓取。";
  return "";
}
