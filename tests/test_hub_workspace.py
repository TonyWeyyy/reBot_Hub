"""No robot, calibration or cloud access. Validate the workbench boundaries."""
import json
import threading
import shutil
from types import SimpleNamespace
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from rebot_agent.assistant import Assistant, detect
from rebot_agent.development import DevJobs, checked_path, snapshot, version, run_check
from rebot_agent.knowledge import Knowledge, GUIDES, guide, topic
from rebot_agent.llm_router import MultiBackendLLMRouter
from rebot_agent.research import fetch_public
from rebot_agent.orchestrator import AgentTurnResponse
from rebot_contracts import get_hub_root, load_profile
from rebot_gateway.agent_workspace import Workspace
from rebot_gateway.app import ChatRequest
from rebot_gateway import workbench

ROOT=get_hub_root()


def test_catalog_images_and_profiles(tmp_path,monkeypatch):
    rows=list(workbench.combinations())
    assert len({r["image"] for r in rows})==len(rows)==24
    for r in rows:
        assert (ROOT/"apps/web/public"/r["image"].lstrip("/")).read_bytes().startswith(b"\x89PNG")
        assert (r["tactile_pads"]!="none")==(r["end_effector"]=="tactile_gripper_v13")
    monkeypatch.setattr(workbench,"personal",lambda:tmp_path)
    p=load_profile(workbench.by_id("b601_rs_gemini2_rigid_tactile"))
    assert not p.primary_robot().end_effector.tactile_sensor
    assert not p.primary_robot().calibration_status.tactile_stale
    with pytest.raises(HTTPException):
        workbench.manage(p,"save","只读",p.profile_id)
    p.assembly.wrist_xyz_m=(.1,.2,.3)
    p.assembly.mount_mass_kg=.055
    key=workbench.manage(p,"create","工位一","")["profile_id"]
    q=load_profile(workbench.by_id(key))
    assert q.assembly==p.assembly
    workbench.manage(q,"rename","工位二",key)
    assert load_profile(workbench.by_id(key)).description=="工位二"
    other=workbench.manage(q,"copy","副本",key)["profile_id"]
    assert key!=other
    with pytest.raises(HTTPException):
        workbench.manage(q,"delete","",key)
    workbench.manage(q,"delete","",other)
    assert not (tmp_path/(other+".yaml")).exists()


def test_readonly_qa_routes_and_guide_sources():
    prompts=json.loads((ROOT/"tests/fixtures/hub_qa.json").read_text())
    assert len({row[0] for row in GUIDES})==9
    assert sum(map(len,prompts.values()))>=100
    for row in GUIDES:
        desc=guide(row)
        assert (ROOT/desc["source"]).is_file()
        prior=""
        for question in prompts[desc["key"]]:
            assert detect(question,{}) in ("help","diagnose")
            prior=topic(question,prior=prior)["key"]
            assert prior==desc["key"]
    for q in ("解释自动标定","抓取会直接执行吗","不要执行，只讲解自动归位","这个按钮有什么用"):
        assert detect(q,{})=="help"


def test_index_incremental_and_sessions(tmp_path):
    source=tmp_path/"packages/demo.py"
    source.parent.mkdir()
    source.write_text("def inspect_gripper(): pass")
    k=Knowledge(root=tmp_path,storage=tmp_path/"db")
    assert k.search("inspect_gripper")[0]["source"]=="packages/demo.py"
    source.unlink()
    k.updated=0
    assert not k.search("inspect_gripper")
    k.remember("k","s","如何安装附件","父连杆","cad",{"job":"a"})
    assert k.sessions("安装")["sessions"][0]["id"]=="s"
    assert k.history("s")[0]["extra"]=={"job":"a"}
    assert not k.history("other")


def test_permissions_and_idempotence(tmp_path):
    app=FastAPI()
    k=Knowledge(storage=tmp_path)
    calls=[]
    def route(*args):
        calls.append(args)
        return AgentTurnResponse(turn_id="t",tier="llm",reply="ok")
    ctx=SimpleNamespace(agent=SimpleNamespace(assistant=SimpleNamespace(knowledge=k),_route=route))
    w=Workspace(ctx,app)
    @app.post("/turn")
    def turn(req:ChatRequest,request:Request):
        return w.run(req,w.authorize(request,req))
    client=TestClient(app)
    remote={"x-rebot-simulate-remote":"1","x-rebot-task":"k"}
    assert client.get("/api/agent/sessions",headers=remote).status_code==403
    assert client.post("/api/agent/jobs/abc",headers=remote,json={"action":"apply"}).status_code==403
    assert client.post("/api/agent/jobs/abc",json={"action":"apply"}).status_code==403
    body=dict(message="这个怎么用",request_id="k",session_id="one")
    for opts in (dict(cloud=True),dict(web=True),dict(mode="develop")):
        assert client.post("/turn",json=body|opts).status_code==403
        assert client.post("/turn",json=body|opts,headers=remote).status_code==403
    assert client.post("/turn",json=body|dict(cloud=True,attachment="file"),headers={"x-rebot-task":"k"}).status_code==403
    for _ in range(2):
        assert client.post("/turn",json=body).json()["reply"]=="ok"
    assert len(calls)==len(k.history("one"))==1
    with pytest.raises(ValueError):
        w.run(ChatRequest(**(body|dict(message="别的任务"))),True)


def test_local_default_no_cloud(tmp_path,monkeypatch):
    router=MultiBackendLLMRouter(primary_backend="auto",keys_file=tmp_path/"keys.json")
    monkeypatch.setattr(router,"refresh_local_models",lambda **kwargs:None)
    assert set(router._build_candidate_chain())<={"ollama","local_vllm","mock"}
    for target in ("https://127.0.0.1/","https://[::1]/","http://invalid/"):
        with pytest.raises(ValueError):
            fetch_public(target)
    p=load_profile(workbench.by_id("b601_rs_gemini2_soft_tactile"))
    monkeypatch.setattr(router,"has_live_llm",lambda:False)
    a=Assistant(SimpleNamespace(profile=p,llm_router=router))
    a.knowledge=Knowledge(root=tmp_path,storage=tmp_path/"db")
    assert "软爪" in a.answer("我现在用的是什么夹爪？","help",{}).reply
    assert "不支持" in a.answer("硬爪支持触觉吗？","help",{}).reply
    answer=a.answer("这个怎么用","help",dict(panel="urdf",control="导入自定义 CAD 部件"))
    assert "离线" in answer.reply and "凸包" in answer.reply
    assert not answer.proposed_graph


def test_review_requires_clean_revision(tmp_path):
    jobs=DevJobs(None)
    jobs.root=tmp_path
    src=tmp_path/"packages/test.py"
    src.parent.mkdir()
    src.write_text("before")
    for bad in ("../foo.py","packages/../test.py","apps/node_modules/a.ts","configs/keys.json"):
        with pytest.raises(ValueError):
            checked_path(tmp_path,bad)
    jobs.jobs["j"]=dict(state="review",base=version(snapshot(tmp_path)),revision="rev",cancel=threading.Event(),
                        changes={"packages/test.py":"after"},diff="before -> after")
    with pytest.raises(ValueError):jobs.decide("j","apply","wrong")
    src.write_text("new user changes")
    with pytest.raises(ValueError):jobs.decide("j","apply","rev")
    jobs.decide("j","cancel","")
    with pytest.raises(ValueError):jobs.decide("j","apply","rev")
    assert jobs.status("j")["diff"] and src.read_text()=="new user changes"


@pytest.mark.skipif(not shutil.which("bwrap") or not (ROOT/"apps/node_modules").is_dir(), reason="local sandbox dependencies")
def test_isolated_checks(tmp_path):
    (tmp_path/"tests").mkdir()
    (tmp_path/"tests/test_isolation.py").write_text("""
def test_private():
    import os,socket
    from pathlib import Path
    for p in ('/dev/video0','/dev/tactile_left','/home','/run','/repo/.git','/repo/configs','/tmp/assets/calibrations'):
        assert not Path(p).exists()
    assert not os.environ.get('TEST_PRIVATE_TOKEN')
    assert not any(name.startswith('can') for i,name in socket.if_nameindex())
    assert socket.socket().connect_ex(('127.0.0.1',8080))!=0
    assert not os.access('/repo/tests',os.W_OK)
""")
    for check in ("tests/test_isolation.py","mujoco"):
        result=run_check(ROOT,tmp_path,check,threading.Event())
        assert result["ok"],result
