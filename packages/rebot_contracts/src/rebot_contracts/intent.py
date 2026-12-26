"""Shared, side-effect-free policy for speech and text commands."""
import re
import unicodedata

APPROVE = frozenset(("确认执行", "同意执行", "批准执行", "批准运行", "开始执行", "确认运行",
                     "执行吧", "批准", "approve", "confirm run"))
RESET = frozenset(("解除急停", "复位急停", "急停复位", "清除急停", "clear estop", "reset estop",
                   "reset e-stop", "reset emergency stop", "clear emergency stop"))
STOP = ("急停", "紧急停止", "立刻停", "马上停", "停下", "停止运动", "别动", "救命",
        "stop now", "estop", "e-stop", "emergency stop", "halt", "freeze")
_NEGATIVE = re.compile(
    r"无需|无须|不要再|不(?:需要|想|打算|准备|同意|用|要|能|可|必|批准|执行|同意|确认|回零|归位|继续|抓|放|使能|恢复|启动|允许|开|动|进行)|"
    r"没(?:有)?(?:批准|确认|同意|让|要|说|授权)|禁止|拒绝批准|尚未|未批准|取消批准|"
    r"(?<![识类分特区级])别(?![的致人])|为什么|怎么|如何|什么|是否|吗|[?？]|"
    r"\b(?:don['’]?t|do not|disapprove|unapproved|never|not|no|why|how|should|would|could|can i|did i|if)\b"
)


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split()).strip(" 。!.")


def non_action(text: str) -> bool:
    return bool(_NEGATIVE.search(normalized(text)))


def emergency(text: str) -> bool:
    phrase = normalized(text)
    for reset in sorted(RESET, key=len, reverse=True):
        phrase = phrase.replace(reset, "")
    return phrase.strip() in {"停", "stop"} or any(k in phrase for k in STOP)


def approves(text: str) -> bool:
    return normalized(text) in APPROVE
