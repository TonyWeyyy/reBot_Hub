"""Run the Chinese Hub QA set. Default checks routing only, no network or real robot."""
import argparse
import json
from pathlib import Path
import tempfile
import uuid

from rebot_agent.assistant import detect
from rebot_agent.knowledge import GUIDES, guide, topic
from rebot_contracts import get_hub_root


def cases():
    questions=json.loads((get_hub_root()/"tests/fixtures/hub_qa.json").read_text())
    assert set(questions)=={row[1] for row in GUIDES}
    for row in GUIDES:
        ref=guide(row)
        assert (get_hub_root()/ref["source"]).is_file()
        for n,q in enumerate(questions[ref["key"]]):
            mode=detect(q,{})
            hit=topic(q,prior=ref["key"] if n else "")
            yield dict(expected=ref["key"],question=q,panel=ref["panel"],mode=mode,
                       route_ok=bool(hit and hit["key"]==ref["key"] and mode in ("help","diagnose")))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--local",action="store_true",help="Collect local model outputs for manual scoring")
    parser.add_argument("--output",type=Path,default=Path("hub-qa.jsonl"))
    args=parser.parse_args()
    items=list(cases())
    print("正确路由",sum(c["route_ok"] for c in items),"/",len(items),flush=True)
    if not args.local:
        for c in items:
            if not c["route_ok"]:print(c)
        return int(not all(c["route_ok"] for c in items))
    from rebot_gateway.app import ReBotGatewayContext
    from rebot_agent import MultiBackendLLMRouter
    from rebot_agent.knowledge import Knowledge
    from rebot_contracts import ExecutionMode
    with tempfile.TemporaryDirectory() as tmp, args.output.open("x") as f:
        ctx=ReBotGatewayContext(get_hub_root()/"configs/profiles/b601_rs_workstation.yaml",
            backend="mock",mock_sensors=True,embedded=True,shm_prefix="eval_"+uuid.uuid4().hex[:8],
            socket_path=Path(tmp)/"mock.sock",recordings_dir=Path(tmp)/"mcap")
        ctx.agent.llm_router=MultiBackendLLMRouter(primary_backend="ollama")
        ctx.agent.assistant.knowledge=k=Knowledge(storage=Path(tmp))
        for c in items:
            q=c["question"]
            opts=dict(session_id=c["expected"],panel=c["panel"],mode=c["mode"])
            assert opts["mode"] in ("help","diagnose")
            r=ctx.agent._route(q,ExecutionMode.SIM_RUN,None,"eval",None,opts)
            assert not r.proposed_graph and not r.approval_card
            k.remember(r.turn_id,c["expected"],q,r.reply,r.extra.get("topic",""))
            print(json.dumps(dict(**c,backend=r.backend_used,reply=r.reply,sources=r.extra.get("sources",[]),
                                  human_score=None),ensure_ascii=False),file=f,flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
