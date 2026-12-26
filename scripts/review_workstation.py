"""Read-only event and MCAP inventory. Optional JSONL rows contain one labeled trial per trial_id."""
import argparse
import json
from collections import Counter
from pathlib import Path

from mcap.reader import make_reader
from rebot_contracts.diagnostics import summarize
from rebot_contracts import get_assets_root, get_hub_root

OUTCOMES = ("detected", "locked", "grasped", "slipped", "unintended_action")


def metrics(trials):
    by_id = {}
    for t in trials:
        key = t["trial_id"]
        if not key or key in by_id:
            raise ValueError("缺失或重复的试次编号")
        if any(t.get(k) is not None and type(t[k]) is not bool for k in OUTCOMES):
            raise ValueError("试次标签必须为布尔值或 null")
        by_id[key] = t
    result = {}
    for k in OUTCOMES:
        valid = [t[k] for t in by_id.values() if t.get(k) is not None]
        result[k] = {"positive": sum(valid), "labeled": len(valid), "rate": sum(valid)/len(valid) if valid else None}
    return result


def recording(path):
    topics = Counter()
    runs = set()
    paired = 0
    depth_key = None
    with path.open("rb") as f:
        for _, channel, msg in make_reader(f).iter_messages():
            topic = channel.topic
            topics[topic] += 1
            if topic not in ("/camera/depth/metric", "/camera/rgb/jpeg", "/graph/event"):
                continue
            body = json.loads(msg.data)
            if body.get("run_id"):
                runs.add(body["run_id"])
            if topic == "/camera/depth/metric":
                depth_key = (msg.log_time, body.get("camera"))
            if topic == "/camera/rgb/jpeg" and body.get("paired") and depth_key == (msg.log_time, body.get("camera")):
                paired += 1
    return {"file": path.name, "topics": dict(topics), "rgbd_pairs": paired, "run_ids": sorted(runs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=get_hub_root() / "hub_log")
    parser.add_argument("--recordings", type=Path, default=get_assets_root() / "recordings")
    parser.add_argument("--trials", type=Path)
    args = parser.parse_args()
    trials = [json.loads(s) for s in args.trials.read_text().splitlines() if s.strip()] if args.trials else []
    print(json.dumps({"sessions": [summarize(p) for p in sorted(args.logs.glob("*desktop_real/events.jsonl"))],
                      "recordings": [recording(p) for p in sorted(args.recordings.glob("*.mcap"))],
                      "trial_metrics": metrics(trials)}, ensure_ascii=False, indent=2))
