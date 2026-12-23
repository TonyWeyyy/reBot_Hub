"""Shared JSON/SSE task execution. Privileged actions stay off the tool bus."""
import hashlib
import threading
from concurrent.futures import Future
from urllib.parse import urlsplit

from fastapi import HTTPException, Request
from pydantic import BaseModel
from typing import Literal
from rebot_agent.knowledge import GUIDES, guide


def local(request):
    if not request.client or request.client.host not in ("127.0.0.1","::1","testclient"):
        return False
    if request.headers.get("x-rebot-simulate-remote")=="1" or request.headers.get("x-forwarded-for") or request.headers.get("forwarded"):
        return False
    origin=request.headers.get("origin")
    if origin and urlsplit(origin).netloc != request.headers.get("host"): return False
    return request.url.hostname in ("127.0.0.1","::1","localhost","testserver")


def require_local(request):
    if not local(request): raise HTTPException(403,"仅限本机工作站")


class Note(BaseModel):
    category:Literal["偏好","硬件","项目","故障"]
    body:str


class Decision(BaseModel):
    action:Literal["cancel","apply"]
    revision:str=""


class ResearchConfigBody(BaseModel):
    search_url: str | None = None
    tavily_api_key: str | None = None
    brave_api_key: str | None = None


class Workspace:
    def __init__(self,ctx,app):
        self.ctx=ctx
        agent=ctx.agent.assistant
        self.k=agent.knowledge
        self.requests={}
        self.lock=threading.Lock()

        @app.get("/api/agent/guides")
        def guides():
            return [guide(row) for row in GUIDES]

        @app.get("/api/agent/sessions")
        def sessions(request:Request,q:str="",session:str=""):
            require_local(request)
            return {**self.k.sessions(q),"history":self.k.history(session) if session else []}

        @app.delete("/api/agent/sessions/{key}")
        def forget(request:Request,key:str):
            require_local(request)
            with self.k.db() as db:
                db.execute("DELETE FROM turns WHERE session=?",(key,))
            return {"ok":True}

        @app.post("/api/agent/notes")
        def add_note(request:Request,note:Note):
            require_local(request)
            self.k.save_note(note.category, note.body)
            return {"ok":True}

        @app.delete("/api/agent/notes/{key}")
        def delete_note(request:Request,key:int):
            require_local(request)
            with self.k.db() as db: db.execute("DELETE FROM notes WHERE id=?",(key,))
            return {"ok":True}

        @app.get("/api/agent/knowledge")
        def search(request:Request,q:str,path_prefix:str=""):
            require_local(request)
            return self.k.search(q,8,path_prefix=path_prefix)

        @app.get("/api/agent/research_config")
        def get_research_cfg(request:Request):
            require_local(request)
            from rebot_agent.research import get_research_config
            return get_research_config()

        @app.post("/api/agent/research_config")
        def set_research_cfg(request:Request, body:ResearchConfigBody):
            require_local(request)
            from rebot_agent.research import save_research_config
            try:
                return save_research_config(
                    search_url=body.search_url,
                    tavily_api_key=body.tavily_api_key,
                    brave_api_key=body.brave_api_key,
                )
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc

        @app.get("/api/agent/jobs")
        def list_jobs(request:Request):
            require_local(request)
            return {"jobs": agent.jobs.list_jobs()}

        @app.get("/api/agent/jobs/{key}")
        def status(request:Request,key:str):
            require_local(request)
            if key not in agent.jobs.jobs:raise HTTPException(404,"开发任务不存在或服务已重启")
            return agent.jobs.status(key)

        @app.post("/api/agent/jobs/{key}")
        def decide(request:Request,key:str,decision:Decision):
            require_local(request)
            if request.headers.get("x-rebot-review")!=key:raise HTTPException(403,"请在本机审查面板确认")
            try:
                agent.jobs.decide(key,decision.action,decision.revision)
                return agent.jobs.status(key)
            except (ValueError,KeyError) as exc:raise HTTPException(409,str(exc)) from exc

    def authorize(self,request,req):
        privileged=req.web or req.cloud or req.share or req.mode=="develop"
        if privileged:
            require_local(request)
            if req.source!="web" or not req.request_id or request.headers.get("x-rebot-task")!=req.request_id:
                raise HTTPException(403,"本次任务缺少授权")
        if req.cloud and (req.image or req.attachment) and not req.share:
            raise HTTPException(403,"云端读取附件需另行授权")
        if req.image and not req.image.startswith(("data:image/png;base64,","data:image/jpeg;base64,")):
            raise HTTPException(400,"仅支持 JPG 和 PNG")
        return local(request)

    def run(self,req,local_user,emit=None):
        from rebot_agent.orchestrator import REFLEX_ESTOP_TOKENS
        key=req.request_id
        emergency=any(x in req.message.lower() for x in REFLEX_ESTOP_TOKENS)
        if key and not emergency:
            fingerprint=hashlib.sha256(req.model_dump_json().encode()).digest()
            with self.lock:
                if key in self.requests:
                    prev,owner,future=self.requests[key]
                    if prev!=fingerprint or owner!=local_user:raise ValueError("任务编号已被使用")
                    new=False
                else:
                    new=True
                    future=Future()
                    self.requests[key]=(fingerprint,local_user,future)
                    if len(self.requests)>256:
                        for old,(_,_,f) in self.requests.items():
                            if f.done():
                                self.requests.pop(old)
                                break
            if not new:return future.result(timeout=240)
        try:
            opts=req.model_dump()
            opts["local"]=local_user
            if not local_user:
                opts["session_id"]="remote"
                opts["remote"]=True
            res=self.ctx.agent._route(req.message,req.execution_mode,None,req.source,emit,opts)
            payload=res.to_dict()
            if res.approval_card:self.ctx.companion.set_mirrored_card(payload["approval_card"])
            if key and not emergency and local_user:
                self.k.remember(key,req.session_id,req.message,res.reply,res.extra.get("topic",""),{k:v for k,v in res.extra.items() if k in ("mode","topic","title","sources","job","open_panel","plan","research_error","tool_calls","suggested_note")})
            if key and not emergency:future.set_result(payload)
            return payload
        except Exception as exc:
            if key and not emergency:future.set_exception(exc)
            raise
