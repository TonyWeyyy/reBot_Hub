"""Ground a noun phrase against a snapshot without using detection order."""
import re

ALIASES = {"蓝杯": "blue_cup", "杯子": "cup", "水杯": "cup", "杯": "cup", "方块": "block",
           "瓶": "bottle", "托盘": "tray", "盒": "box", "cup": "cup", "block": "block",
           "bottle": "bottle", "tray": "tray", "box": "box"}
COLORS = {"蓝": "blue", "红": "red", "绿": "green", "黄": "yellow", "黑": "black", "白": "white"}


def noun(phrase):
    return next((v for k, v in ALIASES.items() if k in phrase), "")


def resolve(text, belief):
    subject, *tail = re.split(r"放(?:入|进|到|在|至)|送到|移至|置于|\b(?:into|onto|in|to|on)\b",
                              text.lower(), maxsplit=1)
    dest_text = tail[0] if tail else ""
    dest = noun(dest_text)
    if not dest:
        if "左" in dest_text or "left" in dest_text:
            dest = "left_zone"
        elif "右" in dest_text or "right" in dest_text:
            dest = "right_zone"
    if not tail and any(k in subject for k in ("托盘", "tray")) and noun(subject) != "tray":
        dest = "tray"
    objects = list(belief.detected_objects)
    ids = re.findall(r"#(\d+)(?![a-z0-9_])", subject)
    if "#" in subject:
        matches = [o for o in objects if str(o.obj_id) in ids]
        if len(ids) != 1 or len(matches) != 1:
            return "", dest, matches, True
        obj = matches[0]
        requested = noun(subject)
        color = next((v for k, v in COLORS.items() if k in subject or v in subject), "")
        if ((requested and requested.split("_")[-1] not in obj.label.lower())
                or (color and color not in (obj.color_tag + " " + obj.label).lower())):
            return "", dest, [], True
        return obj.label, dest, matches, False
    kind = noun(subject)
    color = next((v for k, v in COLORS.items() if k in subject or v in subject), "")
    def match(o):
        label = o.label.lower()
        tag = (o.color_tag or "").lower()
        if color and color not in (label + " " + tag):
            return False
        if kind:
            return kind.split("_")[-1] in label
        return bool(color or (label and label in subject) or (tag and tag != "unknown" and tag in subject))
    candidates = [o for o in objects if match(o)]
    if len(candidates) > 1 and re.search(r"左|右|left|right", subject):
        centers = [(o.bbox_xyxy[0] + o.bbox_xyxy[2], o) for o in candidates]
        extreme = (min if re.search("左|left", subject) else max)(v for v, _ in centers)
        candidates = [o for v, o in centers if v == extreme]
    return (candidates[0].label if len(candidates) == 1 else kind), dest, candidates, len(candidates) > 1

def candidate_cards(choices, bridge):
    """Attach small reference crops when fresh wrist imagery is available."""
    cards = [{"id": o.obj_id, "label": o.label, "bbox": o.bbox_xyxy,
              "color": o.color_tag, "position": o.position_base_m} for o in choices]
    try:
        import base64
        import cv2
        frame = bridge.read_camera("wrist_rgbd", max_age_s=.3, include_depth=False)
        if frame is None:
            return cards
        rgb = frame[0]
        h, w = rgb.shape[:2]
        for card in cards[:8]:
            x, y, right, bottom = map(int, card["bbox"])
            crop = rgb[max(0, y):max(0, min(bottom, h)), max(0, x):max(0, min(right, w))]
            if not crop.size:
                continue
            scale = 168 / max(crop.shape[:2])
            thumb = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 77])
            if ok:
                card["thumb"] = base64.b64encode(jpeg).decode("ascii")
    except Exception:  # Optional image assistance must not turn ambiguity into execution.
        pass
    return cards
