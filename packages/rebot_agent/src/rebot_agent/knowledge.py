"""Local, version-aware knowledge and conversation store. No network during indexing."""
from __future__ import annotations
import json
import os
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from rebot_contracts import get_assets_root, get_hub_root

# Page, topic, synonyms, guide and implementation source. Shared by UI and model.
GUIDES = [
 ("urdf","cad","导入自定义 CAD 部件|CAD|检查干涉|挂载|安装附件|凸包|STEP|STP|STL|3mf|碰撞检测|质心|自定义工具|网格",
  "URDF 硬件装配 → 导入自定义 CAD 部件。输入质量 g，选自动或 mm/cm/m，上传 STEP、STP、STL、3MF、OBJ、PLY。核对尺寸、原点、质心与惯量。双击父连杆（如 link6），拖动手柄或填 XYZ mm 和 RPY °，检查干涉后挂载并应用。固定附件不生成活动关节或驱动。URDF 与 MJCF 使用凸包，零位和 HOME 各采样 0/25/50 mm 开度，不代表全路径无碰撞。","CustomCadManagerCard"),
 ("urdf","profiles","我的硬件档案|硬件档案|硬件档案列表|预设|另存为|切换档案|几个档案|配置文件|工作站",
  "URDF 硬件装配 → 我的硬件档案。列表显示已保存的工作站、三个内置预设和个人档案。要看所有组合请展开硬件组合库。当前配置另存为保存已应用状态，个人档案支持重命名、复制、覆盖与删除。对比并切换会校验模型，确认后应用。","HardwareProfiles"),
 ("urdf","combinations","硬件组合库|兼容|多少种|相机支架|Gemini|D435|D405|无相机|预览图",
  "展开硬件组合库，用空格组合搜索夹爪、相机、支架。三款夹爪各有七种带相机组合和一种无相机组合。点击缩略图只加载草稿，核对变化后生成并应用。","UrdfHotSwapCard"),
 ("urdf","assembly","夹爪|硬爪|软爪|触觉传感器|指尖|末端|V13|SEN0705|URDF|MJCF|装配|换爪",
  "当前工作站显示已应用装配，草稿需生成并应用才生效。硬爪和 TPU 软爪均不支持触觉传感器，普通抓取走 J7 力矩控制。自研 V13.1 固定双侧 SEN0705，实机抓取需要双指验证。支架位置 mm，角度 °，质量 g。换装前结束任务与录制、释放工件、可靠支撑并失能。","UrdfHotSwapCard"),
 ("urdf","usb","USB 相机分配|摄像头|相机序列号|绑定相机|外置相机","在 URDF 硬件装配的 USB 相机分配中核对型号、序列号与腕部/外部槽位，再绑定设备。实际相机身份变化后检查手眼标定。","UsbCameraAssignCard"),
 ("calib","gravity","重力补偿|下坠|下垂|重力标定|摩擦|悬停|动力学|参数辨识","标定与调参 → 辨识与重力补偿。先核对装配版本、负载质量和质心、重力标定状态与日志。手动拖动补偿测试、自动悬停和参数辨识是不同流程。需要运动的操作须另行审核。","GuidedCalibrationCenter"),
 ("calib","handeye","手眼|外参|标定板|眼在手|相机标定|ArUco","标定与调参 → 手眼标定。确认相机和眼在手上或手外模式，核对标定板尺寸与安装位置，再按向导采集多姿态样本并检查误差。更换支架或相机后重新核验。","GuidedCalibrationCenter"),
 ("calib","touch","触觉归零|触觉标定|左右核验|双指核验|触觉校准","仅自研 V13.1 可用。标定与调参 → SEN0705 触觉归零。确认稳定支撑且失能，按空载归零、左指、右指顺序核验。模拟数据不能替代实机标定。","GuidedCalibrationCenter"),
 ("calib","tune","自动整定|系统体检|MIT|kp|kd|Doctor|增益","标定与调参 → 运行 Doctor 体检，查看警告和失败项。MIT kp/kd 整定涉及关节运动，先做预检，核对工作空间与装配。","GuidedCalibrationCenter"),
 ("monitor","streams","五联监控|画面|视频流|深度图|RGB|点云|桌面上","五联监控查看图像、深度、点云和场景识别，先确认相机绑定与在线状态。触觉阵列仅在已安装的自研夹爪上可用。","App"),
 ("monitor","grasp","视觉抓取|观测位姿|抓杯子|识别类别|抓取算法|抓取候选","打开视觉抓取向导，核对观测位姿、类别与识别阈值，在五联监控选择目标；先在数字孪生预演，实机执行须独立审批。","App"),
 ("twin","twin","数字孪生|3D|孪生图层|光轴|三维视图|预演","3D 数字孪生显示当前模型、关节姿态和场景，可在图层核对光轴与质心。预演用于检查候选动作，不能证明实机路径安全。","App"),
 ("twin","teleop","遥操作|手掌|跟随|末端拖动|IK|逆运动学","3D 数字孪生 → 遥操作。先预览目标和可达性，确认当前控制权、执行模式、工作空间和保护状态。预览和向实机下发动作分开。","TwinOperatorPanel"),
 ("twin","tcp","TCP|枢轴|定点巡游|轨道","数字孪生的 TCP 枢轴工具用于围绕指定支点改变姿态。核对工具中心和角度范围，先仿真检查，再决定是否执行。","TcpPivotPanel"),
 ("twin","impedance","笛卡尔|阻抗|柔顺","笛卡尔阻抗面板用于配置末端平移和转动响应。确认当前模式及限制，在仿真中验证，实机启动需另行审批。","CartesianImpedancePanel"),
 ("skills","skills","技能库|技能列表|插件|技能文件|SKILL.md|workflow.yaml|可用技能","技能库可搜索技能并查看用途、触发词、风险等级和工作流。技能由 SKILL.md 描述，workflow.yaml 编排插件。加载任务图后核对参数与硬件要求。","SkillsLibraryView"),
 ("graph","graph","混合任务图|节点|连线|断点|任务编排|工作流|任务图","混合任务图用于编排动作、感知和条件节点。可从技能加载，核对插件参数、连接、断点和执行模式，再预演或提交审批。","App"),
 ("graph","teach","拖动示教|拖拽示教|示教路径|回放路径|关键点","向 Agent 明确请求开始拖动示教后按卡片操作。Space 开始或暂停，G 控制夹爪，Enter 结束并命名。回放指定路径前需预检和审批。","App"),
 ("motors","bus","电机与总线|电机温度|CAN|总线|电机扫描|关节零偏|电机自检","电机与总线查看设备、关节状态、通信和温度。区分读取状态、扫描、自检和写参数。零偏变化后检查相关标定。","MotorStudioView"),
 ("mlrl","ml","ML|RL|训练|强化学习|模仿学习|数据集|策略|工坊","ML & RL 工坊管理数据集与训练任务。先核对录制数据、观测和动作字段，选择训练任务，在仿真验证模型后再考虑部署。","MLRLStudio"),
 ("mcap","mcap","黑盒|MCAP|录制|录像|回放|录音","黑盒与设置用于查看和管理 MCAP 录制、时间轴与回放。确认录制状态与传感器来源，换装前先结束录制。","App"),
 ("mcap","mobile","手机|移动端|配对|二维码|局域网","黑盒与设置 → 多端配对。确认同一局域网后使用配对入口。移动端不能合入开发补丁。","App"),
 ("mcap","model","推理模型|Ollama|大模型|云端|本地模型|离线|模型设置","从聊天框模型选择器刷新本地模型并检查连接。默认使用本地推理。联网检索与云端推理分开授权，仅本次有效。无可用模型时可查本地资料。","ModelCatalogSettingsCard"),
 ("mcap","agent","开发助手|研究助手|智能助手|Agent|隔离开发|代码审查|合入|聊天记录","在聊天栏选助手、诊断、研究或开发。开发助手在隔离快照中修改和测试，查看差异、风险和测试报告后仅本机可确认合入。合入不自动部署。","App"),
]
GUIDE_META: dict[str, dict[str, str]] = {
    "cad": {"units": "mm / ° / g", "requirements": "固定附件支持 STEP/STP/STL/3MF/OBJ/PLY", "limits": "5 组姿态 × 3 开度静态检查，不覆盖全路径轨迹，不生成关节或驱动"},
    "profiles": {"units": "—", "requirements": "内置预设只读，个人档案保存在资产目录", "limits": "不允许删除当前生效档案"},
    "combinations": {"units": "—", "requirements": "共 24 种基础组合", "limits": "点选仅加载草稿，需生成并应用才生效"},
    "assembly": {"units": "mm / ° / g", "requirements": "V13.1 固定双侧 SEN0705，硬/软爪无触觉", "limits": "换装前必须失能且可靠支撑机械臂"},
    "usb": {"units": "USB 序列号", "requirements": "实体相机连接", "limits": "更换物理设备后需重新检查手眼标定"},
    "gravity": {"units": "N·m / rad / rad/s", "requirements": "真机需先通过右墙 340 mm 与路径现场验收", "limits": "离线预检不能替代现场验收"},
    "handeye": {"units": "mm / rad", "requirements": "ArUco DICT_4X4_50 标定板", "limits": "更换支架或相机后外参失效"},
    "touch": {"units": "ADC 计数", "requirements": "仅自研 V13.1 可用", "limits": "硬爪/软爪不可用；模拟数据不能代替实机标定"},
    "tune": {"units": "kp / kd", "requirements": "自动整定涉及关节运动", "limits": "先运行 Doctor 体检与预检"},
    "wall": {"units": "mm / s / rad/s²", "requirements": "需现场实测确认 -Y 方向、外形包络与带载停止能力", "limits": "不得用配置范围端点代替实测"},
}


def guide(row):
    panel, key, names, content, source = row
    meta = GUIDE_META.get(key, {})
    return dict(
        panel=panel,
        key=key,
        title=names.split("|")[0],
        content=content,
        source="apps/web/src/" + ("App" if source == "App" else "components/" + source) + ".tsx",
        units=meta.get("units", "—"),
        requirements=meta.get("requirements", "—"),
        limits=meta.get("limits", "—"),
    )


def topic(message,panel="",prior=""):
    low = message.lower()
    ranked=[]
    for row in GUIDES:
        score=max([len(t) for t in row[2].lower().split("|") if t in low] or [0])
        if score: ranked.append((score+(row[0]==panel)*.25,row))
    if ranked:return guide(max(ranked,key=lambda pair:pair[0])[1])
    for row in GUIDES:
        if row[1]==prior:return guide(row)
    return next((guide(x) for x in GUIDES if x[0]==panel),None)


def tokenize(text):
    words=re.findall(r"[a-zA-Z_][a-zA-Z_0-9]*|[一-鿿]+|\d+", text.lower())
    return [t for w in words for t in ([w] if w.isascii() or len(w)<2 else [w[i:i+2] for i in range(len(w)-1)])]


class Knowledge:
    def __init__(self, root=None, storage=None):
        self.root=Path(root or get_hub_root()).resolve()
        self.storage=Path(storage or get_assets_root()/"hub_agent")
        self.storage.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.lock=threading.RLock()
        self.updated=0.
        with self.db() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, stamp TEXT);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(terms, path UNINDEXED, line UNINDEXED, body UNINDEXED);
            CREATE TABLE IF NOT EXISTS turns(id TEXT PRIMARY KEY, session TEXT, created REAL, question TEXT, answer TEXT, topic TEXT);
            CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY, category TEXT, body TEXT);
            """)
            if "extra" not in {row[1] for row in db.execute("PRAGMA table_info(turns)")}:
                db.execute("ALTER TABLE turns ADD COLUMN extra TEXT DEFAULT '{}'")

    @contextmanager
    def db(self):
        db=sqlite3.connect(self.storage/"knowledge.sqlite",timeout=20)
        try:
            with db: yield db
        finally:db.close()

    def refresh(self):
        with self.lock,self.db() as db:
            if time.monotonic()-self.updated<5:return
            old=dict(db.execute("SELECT path,stamp FROM files"))
            paths=[self.root/"README.md"]
            for sub in ("docs","apps/web/src","apps/packages","packages","plugins","skills","tests","scripts","configs"):
                for parent,dirs,files in os.walk(self.root/sub):
                    dirs[:]=[d for d in dirs if d not in ("node_modules","dist","__pycache__","build") and not d.startswith(".")]
                    for f in files:
                        low_f = f.lower()
                        if f.startswith(".") or any(s in low_f for s in ("secret", "key", "token", "credential")):
                            continue
                        if f.endswith((".md",".yaml",".py",".tsx",".ts",".urdf",".xml")):
                            paths.append(Path(parent)/f)
            for p in paths:
                if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(self.root):continue
                st=p.stat()
                rel=str(p.relative_to(self.root))
                stamp=f"{st.st_mtime_ns}:{st.st_size}"
                if old.pop(rel,None)==stamp:continue
                lines=p.read_text(errors="replace").splitlines()
                db.execute("DELETE FROM chunks WHERE path=?",(rel,))
                for i in range(0,len(lines),24):
                    body="\n".join(lines[i:i+26])[:3200]
                    db.execute("INSERT INTO chunks VALUES(?,?,?,?)",(" ".join(tokenize(p.stem+" "+body)),rel,i+1,body))
                db.execute("INSERT OR REPLACE INTO files VALUES(?,?)",(rel,stamp))
            for rel in old:
                db.execute("DELETE FROM files WHERE path=?",(rel,))
                db.execute("DELETE FROM chunks WHERE path=?",(rel,))
            self.updated=time.monotonic()

    def search(self,text,limit=5,path_prefix=""):
        self.refresh()
        tokens = list(dict.fromkeys(tokenize(text)))[:36]
        query=" OR ".join('"'+w+'"' for w in tokens)
        if not query:return []
        prefix = path_prefix.strip().lstrip("./")
        with self.db() as db:
            if prefix:
                rows=db.execute(
                    "SELECT path,line,body FROM chunks WHERE chunks MATCH ? AND path LIKE ? ORDER BY rank LIMIT 24",
                    (query, prefix + "%"),
                ).fetchall()
            else:
                rows=db.execute("SELECT path,line,body FROM chunks WHERE chunks MATCH ? ORDER BY rank LIMIT 24",(query,)).fetchall()
        # Boost exact code symbol / identifier matches lightly before optional embedding re-rank.
        symbols = [s for s in re.findall(r"[a-zA-Z_][a-zA-Z_0-9]{2,}", text) if not s.islower() or "_" in s]
        if symbols and rows:
            def _sym_score(r):
                body = r[2]
                return sum(2 if re.search(rf"\b(def|class|interface|function|export)\s+{re.escape(s)}\b", body) else (1 if s in body else 0) for s in symbols)
            rows = sorted(rows, key=_sym_score, reverse=True)
        # Re-rank lexical candidates with optional local embeddings, without downloading weights.
        model=os.environ.get("REBOT_LOCAL_EMBEDDINGS")
        if model and Path(model).is_dir() and rows:
            try:
                from sentence_transformers import SentenceTransformer
                if not hasattr(self,"embedder"):
                    self.embedder=SentenceTransformer(model,local_files_only=True,device="cpu")
                v=self.embedder.encode([text]+[r[2] for r in rows],normalize_embeddings=True)
                rows=[r for _,r in sorted(zip(v[1:]@v[0],rows),reverse=True)]
            except (ImportError,ValueError,OSError):pass
        # Keep code searches explicit. Historical manuals and test fixtures should not
        # outrank commissioning instructions when answering an operational question.
        if not prefix and not symbols and not re.search(r"版本历史|旧版|变更记录|v[0-9]|test", text.lower()):
            def priority(row):
                path = row[0]
                if path.startswith("tests/") or re.match(r"docs/V[0-9]", path):
                    return 2
                if path in ("docs/HUB_COMMISSIONING_ZH.md", "docs/PROJECT_STATUS.md") or path.startswith("skills/"):
                    return 0
                return 1
            rows.sort(key=priority)
        return [dict(source=r[0],line=r[1],content=r[2][:1050]) for r in rows[:limit]]

    def history(self,session):
        with self.db() as db:
            return [dict(question=q,answer=a,topic=t,extra=json.loads(e)) for q,a,t,e in db.execute(
                "SELECT question,answer,topic,extra FROM turns WHERE session=? ORDER BY created",(session,))]

    def remember(self,key,session,q,a,feature,extra=None):
        with self.db() as db:
            db.execute("INSERT OR IGNORE INTO turns VALUES(?,?,?,?,?,?,?)",(key,session,time.time(),q,a,feature,json.dumps(extra or {})))

    def search_notes(self, query="", category=""):
        with self.db() as db:
            rows = db.execute("SELECT id,category,body FROM notes ORDER BY id DESC").fetchall()
        out = []
        q = query.strip().lower()
        cat = category.strip()
        for i, c, b in rows:
            if cat and c != cat:
                continue
            if q and q not in b.lower() and q not in c.lower():
                continue
            out.append(dict(id=i, category=c, body=b))
        return out

    def save_note(self, category, body):
        clean = body.strip()[:1500]
        if not clean:
            return False
        with self.db() as db:
            dup = db.execute("SELECT 1 FROM notes WHERE category=? AND body=?", (category, clean)).fetchone()
            if dup:
                return False
            db.execute("INSERT INTO notes(category,body) VALUES(?,?)", (category, clean))
        return True

    def sessions(self,query=""):
        with self.db() as db:
            rows = db.execute(
                """SELECT session, MIN(question), COUNT(*), MAX(created)
                   FROM turns
                   WHERE session IN (SELECT session FROM turns WHERE question LIKE ? OR answer LIKE ?)
                   GROUP BY session ORDER BY MAX(created) DESC""",
                ("%"+query+"%",)*2,
            ).fetchall()
            sessions=[dict(id=k, title=(q or "")[:48], count=cnt, updated=ts) for k,q,cnt,ts in rows]
            return dict(sessions=sessions,files=db.execute("SELECT count(*) FROM files").fetchone()[0],
                        notes=[dict(id=i,category=c,body=b) for i,c,b in db.execute("SELECT * FROM notes ORDER BY id DESC")])
