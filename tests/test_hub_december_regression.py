"""Offline system regressions. No physical camera, robot or serial transport."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
import time
from uuid import uuid4

import cv2
import numpy as np
import pytest
import yaml

from rebot_agent.tool_registry import EmbodiedToolRegistry, handover_target
from rebot_calib_plugins.camera_calibration import Checkerboard, check_capture
from rebot_contracts import (CameraFrameMeta, DetectedObject, ExecutionMode, HybridTaskGraphSpec,
                             JointState, ObstacleField, TactileFrame, v13)
from rebot_contracts import camera_binding
from rebot_contracts.shm import ShmTactileChannel
from rebot_core import BeliefStore
from rebot_core.dynamic_scene import DynamicSettings
from rebot_core.tracking_hud import TrackingHud
from rebot_core.vision_grasp_config import VisionGraspConfigStore
from rebot_force_plugins import palm_handover as palm
from rebot_perception_plugins import scene_map
from rebot_perception_plugins.detector_3d import panoramic_scan_and_fuse
from rebot_rt_daemon.daemon import ReBotRTDaemon
from rebot_rt_daemon.stepless_guard import SteplessSession
from rebot_teleop_plugins.palm_follow_v14 import PinchGripperMapper


@pytest.mark.parametrize("rate",[90,180,280])
@pytest.mark.parametrize("fps",[30,60,90])
def test_pinch_rate(rate,fps):
    m = PinchGripperMapper()
    m.max_rate_deg_s = rate
    m.seed(285)
    out = [m.update(0,i/fps,0) for i in range(fps//2+1)]
    assert abs(285-next(x for x in reversed(out) if x is not None)-rate*(.5+.016))<2.01
    assert m.update(0,1,.5) is not None
    assert m.update(0,1.05,1.5) is None
    m.seed(200)
    assert m.update(0,10,0) in (None,200-.016*rate)


def test_force_choice_and_migration(tmp_path):
    path = tmp_path/"vg.json"
    store = VisionGraspConfigStore(path)
    assert v13.resolve_force({}, store.snapshot()) == "L4_standard"
    store.update({"force_tier":"L2_fragile"})
    store.update({"force_control_mode":"stepless"})
    prefs = VisionGraspConfigStore(path).snapshot()
    assert v13.resolve_force({},prefs)=="auto"
    assert v13.resolve_force({"force_control_mode":"tiered"},prefs)=="L2_fragile"
    assert store.snapshot()["force_control_mode"]=="stepless"
    path.write_text('{"force_tier":"auto"}')
    assert VisionGraspConfigStore(path).snapshot()["force_control_mode"]=="stepless"


def tactile(i,**kw):
    return TactileFrame(seq=i,calibration_tag=v13.TAG,v13_verified=True,**kw)


def test_pair_diagnostic_roundtrip_and_latch():
    shm = ShmTactileChannel(create=True,prefix="pair_"+uuid4().hex)
    rt=NS(tactile_guard=NS(session=None),_lease=NS(holder="grasp_pick_close"),
          _tactile_history=[],_tactile_incident=None)
    try:
        for i in range(15):
            shm.write(tactile(i,sensor_error="left_missing" if i==6 else "",pair_valid=i!=6))
            ReBotRTDaemon._record_tactile_sample(rt,shm.read())
        assert rt._tactile_incident["first"]["reason_code"]=="left_missing"
        assert len(rt._tactile_incident["before"])==len(rt._tactile_incident["after"])==5
    finally:
        shm.close()
        shm.unlink()


def test_recovery_requires_two_new_clean_samples(monkeypatch):
    now=1_000_000_000
    monkeypatch.setattr(time,"monotonic_ns",lambda:now)
    s=SteplessSession("test","L4_standard",0,285)
    def tick(frame):
        return s.tick(frame,250,250,0)
    assert tick(None)==250
    now+=20_000_000
    first=tactile(2,monotonic_ns=now)
    assert tick(first)==tick(first)==250
    now+=20_000_000
    assert tick(tactile(3,monotonic_ns=now))<250
    tick(None)
    now+=80_000_000
    assert tick(None)==250 and s.phase=="FAULT_HOLD"


def test_checkerboard_and_resolution_binding(monkeypatch,tmp_path):
    monkeypatch.setattr(camera_binding,"get_assets_root",lambda:tmp_path)
    cam=NS(serial="usb-test",width=640,height=480,driver="uvc")
    b=Checkerboard(cam,20)
    rgb=np.full((480,640,3),245,np.uint8)
    for x,y in np.ndindex(10,7):
        if (x+y)%2:
            rgb[100+y*40:140+y*40,120+x*40:160+x*40]=0
    b.capture(rgb)
    with pytest.raises(ValueError,match="重复"):
        b.capture(rgb)
    pts=np.zeros((54,3),np.float32)
    pts[:,:2]=np.mgrid[:9,:6].T.reshape(-1,2)*.02
    b.points.clear()
    K=np.array([[600.,0,320],[0,600,240],[0,0,1.]])
    for i in range(15):
        pose=np.array([.20*(i%3-1),.19*(i%5-2),.06])
        b.points.append(cv2.projectPoints(pts,pose,np.array([-.08,-.05,.45+i*.01]),K,None)[0])
        b.cells.add((i%3,(i//3)%3))
    assert b.solve(cam)["rms_px"]<.01
    record=camera_binding.camera_intrinsics(cam)
    assert np.allclose(record["camera_matrix"],K,atol=.05)
    cam.width=1280
    assert camera_binding.camera_intrinsics(cam) is None
    with pytest.raises(ValueError):
        camera_binding.save_intrinsics(cam,record)


def test_anchor_rejects_blur_mismatch_duplicate_and_motion():
    st=JointState()
    meta=CameraFrameMeta()
    good=dict(detected=True,marker_id=2,area_ratio=.08,sharpness=50,reproj_err_px=.5)
    check_capture(good,st,meta,2)
    for change in (dict(sharpness=1),dict(marker_id=3),dict(reproj_err_px=9)):
        with pytest.raises(ValueError):
            check_capture({**good,**change},st,meta,2)
    with pytest.raises(ValueError):
        check_capture(good,st,meta,2,[dict(q_act_rad=st.q_act_rad)])
    st.dq_act_rad_s=[.2]*6
    with pytest.raises(ValueError):
        check_capture(good,st,meta,2)


def test_pca_sign_flip_is_display_only():
    hud=TrackingHud(DynamicSettings())
    hud._display_rotation(np.eye(3),1)
    flip=np.diag([-1.,1.,-1.])
    assert np.allclose(hud._display_rotation(flip,1.033),np.eye(3))
    assert flip[0,0]==-1


def test_cloud_archive_and_preview_isolation(tmp_path,monkeypatch):
    monkeypatch.setattr(scene_map,"get_assets_root",lambda:tmp_path)
    sh=NS(workspace_min_m=[-.4,-.4,-.1],workspace_max_m=[.4,.4,.8],table_z_m=0)
    robot=NS(robot_id="fixture",safety_shield=sh)
    scene=scene_map.SceneMap(robot,True)
    depth=np.full((120,160),.5,np.float32)
    depth[30:80,55:100]=.43
    for x in (0,.005):
        T=np.diag([1.,-1.,-1.,1.])
        T[:3,3]=[x,0,.5]
        meta=CameraFrameMeta(t_cam2base_flat16=T.ravel().tolist(),fx=300,fy=300,cx=80,cy=60)
        scene.add((np.full((120,160,3),175,np.uint8),depth,meta),JointState())
    scene.fuse()
    boxes,spheres=scene.geometry([],1)
    assert len(boxes)==len(spheres)==1
    field=ObstacleField(boxes=boxes,spheres=spheres).model_dump(mode="json")
    scene.archive(field,[])
    stored=scene_map.load_scan(robot,True)
    assert stored["obstacles"]==field and stored["count"]>100 and len(stored["views"])==2
    assert not scene_map.load_scan(robot,False)["ok"]
    ctx=NS(execution_mode=ExecutionMode.REAL_DRY_RUN,bridge=NS(read_joint_state=JointState),
           belief=NS(set_shadow_trajectory=lambda *_:None))
    assert panoramic_scan_and_fuse(ctx,dict(viewpoints=[dict(q_rad=[0]*6)])).ok
    assert stored==scene_map.load_scan(robot,True)


def test_handover_target_graph():
    assert handover_target("请把桌面上的 toy 拿过来递给我")=="toy"
    assert handover_target("把玩具递给我")=="toy"
    wf=HybridTaskGraphSpec.model_validate(yaml.safe_load(Path("skills/safe_handover_to_human/workflow.yaml").read_text()))
    orch=NS(bridge=NS(backend_name="mock"),belief=NS(held_object=None),_ops={},
            skill_loader=NS(load_workflow=lambda _:wf),_register_pending_graph=lambda _:None)
    response=EmbodiedToolRegistry._open_force_skill_wizard(NS(orchestrator=orch),
        dict(skill_type="handover",instruction="请把桌面上的 toy 拿过来递给我"),ExecutionMode.REAL_DRY_RUN)
    nodes=response.proposed_graph.nodes
    assert nodes[0].params["query"]==nodes[1].params["exclude_label"]=="toy"
    assert all(n.params["target"]=="toy" for n in nodes[-3:])
    assert "handover_confirm_release" not in response.card.actions
    assert nodes[-1].params["handover_mode"]=="palm"


def test_hand_depth_orientation_identity():
    T=np.diag([1.,-1.,-1.,1.])
    T[2,3]=.7
    meta=CameraFrameMeta(fx=500,fy=500,cx=100,cy=100,t_cam2base_flat16=T.ravel().tolist())
    depth=np.full((200,200),.5)
    lm=[NS(x=.5,y=.75) for _ in range(21)]
    for j,i in enumerate([5,9,13,17]):
        for k in range(4):
            lm[i+k]=NS(x=.65-j*.10,y=.45-k*.07)
    p=palm.palm_center((None,depth,meta),lm,"Left")
    assert np.isclose(p[2],.2)
    with pytest.raises(ValueError):
        palm.palm_center((None,depth,meta),lm,"Right")
    r=palm.Recipient()
    for i in reversed(range(7)):
        r.update(time.monotonic_ns()-i*25_000_000,"Left",p)
    assert r.check() is not None
    r.update(time.monotonic_ns(),"Right",p)
    with pytest.raises(ValueError):
        r.check()


@pytest.mark.parametrize("fault",["duplicate","lateral","no_unload","gap","no_support","none"])
def test_support_evidence(fault):
    proof=palm.Support()
    for n in range(6):
        stamps=(n,n,0 if fault=="duplicate" else n*30_000_000)
        force=[2 if fault=="lateral" else 0,0,0 if fault=="no_support" else 2]
        release=proof.update(stamps,force,1 if fault=="no_unload" else .85,0,.05 if fault=="gap" else .002)
        assert release==(fault=="none" and n==5)

def test_tiered_missing_pair_pause_recovery_and_persistent_stop():
    rt = NS(_v13_close_inhibited=False, _tiered_gap=None,
            tactile_guard=NS(phase="APPROACH",_touch_brake_emitted=False))
    def paused(frame,ms):
        return ReBotRTDaemon._tiered_pause(rt,frame,"L4_standard",ms/1000)
    assert paused(None,0)
    first = tactile(1)
    assert paused(first,20) and paused(first,30)
    assert not paused(tactile(2),40)
    assert paused(None,60) and paused(None,150)
    assert rt._v13_close_inhibited and paused(tactile(3),160)


@pytest.mark.parametrize("fault", ["none","no_support","hand_lost","slip","unconfirmed","cancel"])
def test_fixture_delivery_feedback(monkeypatch, fault):
    # Integrate all phases against an instantaneous position fixture. Simulated time only.
    clock=[10.]
    monkeypatch.setattr(time,"monotonic",lambda:clock[0])
    monkeypatch.setattr(time,"monotonic_ns",lambda:round(clock[0]*1e9))
    monkeypatch.setattr(time,"sleep",lambda dt:clock.__setitem__(0,clock[0]+dt))
    obj=DetectedObject(obj_id=1,label="toy",position_base_m=(.3,0,.04))
    quat=(1.,0.,0.,0.)
    belief=BeliefStore()
    belief.set_held_object("toy")
    belief.held_geometry=(obj,(.3,0,.04),quat)
    recipient=np.array([.30,.04,.12])
    J=np.eye(6)
    ik=NS(dyn=NS(fk_and_jacobian=lambda q:(q[:3],np.eye(3),J)),
          solve=lambda v,*a,**k:(True,np.r_[v,0.,0.,0.],0),segment_clear=lambda *_:True)
    monkeypatch.setattr(palm,"ChainedPinocchioIK",lambda profile:ik)
    def phase():
        return getattr(belief,"contact_progress",{}).get("message","")
    def receiving():
        return "轻轻" in phase()
    def check():
        if fault=="hand_lost" and receiving():
            raise ValueError("手掌丢失")
        return time.monotonic_ns(),recipient+[0,0,.008 if receiving() else 0]
    monkeypatch.setattr(palm,"observe",lambda _:nullcontext(NS(anchor=recipient,check=check)))
    q=np.array([.3,0,.23,0.,0.,0.])
    opened=[]
    def feedback():
        tau=[0.]*6
        if receiving() and fault!="no_support":
            tau[2]=1.5
        return JointState(q_act_rad=list(q),tcp_pos_m=tuple(q[:3]),tcp_quat_wxyz=quat,
                          tau_ext_gmo_nm=tau,gripper_deg=285 if opened else 120,monotonic_ns=time.monotonic_ns())
    def touch():
        force=0 if opened and fault!="unconfirmed" else 300 if receiving() else 380
        return tactile(time.monotonic_ns(),monotonic_ns=time.monotonic_ns(),left_force_adc=force,
                       right_force_adc=force,total_force_adc=2*force,peak_cell_adc=force*.4,
                       slip_detected=receiving() and fault=="slip")
    def send(packet):
        q[:]=packet.q_des_rad
        if packet.lease_id=="force_handover_release":
            opened.append(packet.gripper_deg)
    bridge=NS(backend_name="mock", robot_id="fixture",read_joint_state=feedback,read_tactile=touch,
              get_tactile_guard_status=lambda:dict(v13_held="L4_standard"),
              send_rt_command=send,acquire_motion_lease=lambda holder,mode:NS(lease_id=holder),
              release_motion_lease=lambda _:None,gripper_force_release=lambda:dict(ok=True))
    sh=NS(workspace_min_m=[-.5,-.5,0],workspace_max_m=[.5,.5,.6],workspace_max_radius_m=.65,
          table_z_m=0,table_clearance_m=.015)
    robot=NS(safety_shield=sh,end_effector=NS(open_deg=285))
    ctx=NS(profile=NS(primary_robot=lambda:robot,cameras=[]),execution_mode=ExecutionMode.SIM_RUN,
           bridge=bridge,belief=belief,log_fn=lambda *_:None,
           cancel_event=NS(is_set=lambda:fault=="cancel" and receiving()))
    result=palm.deliver(ctx,{"wait_timeout_s":1})
    assert result.ok==(fault=="none"),result.summary
    assert bool(opened)==(fault in ("none","unconfirmed"))
    if result.ok:
        assert q[2]>.21 and belief.held_object is None
    else:
        assert belief.held_object=="toy"


def test_tare_waits_for_settle_and_verification(monkeypatch,tmp_path):
    from rebot_calib_plugins import tactile_calib
    from rebot_contracts import get_hub_root,load_profile
    import threading
    profile=load_profile(get_hub_root()/"configs/profiles/b601_rs_workstation.yaml")
    robot=profile.primary_robot()
    monkeypatch.setattr(tactile_calib,"get_assets_root",lambda:tmp_path)
    monkeypatch.setattr(v13,"installed",lambda _:True)
    clock=[10.]
    monkeypatch.setattr(time,"monotonic",lambda:clock[0])
    monkeypatch.setattr(time,"monotonic_ns",lambda:round(clock[0]*1e9))
    monkeypatch.setattr(time,"sleep",lambda dt:clock.__setitem__(0,clock[0]+dt))
    tared=[]
    def joints():
        return JointState(gripper_deg=robot.end_effector.open_deg,
                          dq_act_rad_s=[.2 if clock[0]<10.50 else 0]*6,monotonic_ns=time.monotonic_ns())
    sd=NS(_calibration_lock=threading.Lock(),_pair_epoch=2,robot_cfg=robot,
          request_tare=lambda:tared.append(clock[0]),_verified_pair=False)
    bridge=NS(sensor_daemon=sd,mock_sensors=False,read_joint_state=joints,
              read_tactile=lambda:tactile(time.monotonic_ns(),monotonic_ns=time.monotonic_ns()),
              get_safety_status=lambda:NS(motors_enabled=True))
    result=tactile_calib.run_tactile_check(NS(bridge=bridge,profile=profile))
    assert tared[0]>=10.75 and result["next_step"]=="left"
    assert not sd._verified_pair and not result["profile_persisted"]


def test_eth_holdout_protects_previous_binding(tmp_path):
    from test_handeye_upgrade import _generate_eth_samples
    from rebot_calib_plugins.handeye_eih import solve_handeye_eth_axxb
    samples,expected=_generate_eth_samples(8,noise_m=0.)
    opts=dict(cam_id="front_rgb",save_dir=tmp_path,camera_serial="fixture-usb",
              intrinsics=dict(width=640,height=480,serial="fixture-usb",
                              camera_matrix=[[600,0,320],[0,600,240],[0,0,1]],dist_coeffs=[0.]*5))
    result=solve_handeye_eth_axxb(samples,**opts)
    assert result.calibrated and np.allclose(result.t_cam2base_4x4,expected,atol=1e-4)
    valid=result.shared_file_path.read_bytes()
    samples[-1]["marker_cam_xyz"][0]+=.055
    with pytest.raises(ValueError,match="独立验证"):
        solve_handeye_eth_axxb(samples,force_save=True,**opts)
    assert result.shared_file_path.read_bytes()==valid
    assert yaml.safe_load(result.snapshot_path.read_text())["grade"]=="EXCELLENT"


def test_real_chat_route_keeps_toy_in_all_steps(tmp_path,monkeypatch):
    from rebot_contracts import get_hub_root
    from rebot_gateway import ReBotGatewayContext
    monkeypatch.setenv("REBOT_ASSETS_ROOT",str(tmp_path))
    gw=ReBotGatewayContext(get_hub_root()/"configs/profiles/b601_rs_workstation.yaml",
        backend="mock",mock_sensors=True,embedded=True,enable_evdev=False,recordings_dir=tmp_path/"mcap",
        shm_prefix="reg_"+uuid4().hex,socket_path=tmp_path/"rt.sock")
    gw.llm_router.active_backend="mock"
    try:
        turn=gw.agent.handle_chat("请把桌面上的 toy 拿过来递给我",execution_mode=ExecutionMode.REAL_DRY_RUN)
        assert turn.proposed_graph and turn.approval_card,turn.reply
        nodes=turn.proposed_graph.nodes
        assert nodes[0].params["query"]=="toy"
        assert nodes[-1].params["target"]=="toy"
        assert nodes[-1].params["handover_mode"]=="palm"
        assert "handover_confirm_release" not in turn.approval_card.actions
        launches=[]
        monkeypatch.setattr(gw.engine,"start_async",lambda graph:launches.append(graph) or "mock")
        gid=turn.proposed_graph.graph_id
        gw.agent.approve_and_run(gid,execution_mode=ExecutionMode.REAL_DRY_RUN,force_tier="auto")
        assert launches[0].nodes[-2].params["force_tier"]=="auto"
        assert not gw.agent.pending_graphs[gid].nodes[-2].params.get("force_tier")
    finally:
        gw.stop()


def test_simulated_scan_publishes_same_obstacles_as_archive(monkeypatch,tmp_path):
    import threading
    from rebot_contracts import get_hub_root,load_profile
    profile=load_profile(get_hub_root()/"configs/profiles/b601_rs_workstation.yaml")
    robot=profile.primary_robot()
    monkeypatch.setattr(scene_map,"get_assets_root",lambda:tmp_path)
    st=JointState(q_act_rad=robot.home_joints_rad)
    belief=BeliefStore()
    seen=[]
    def travel(path,**kw):
        st.q_act_rad=path[-1]
        seen.append(path[-1])
        return dict(ok=True,arrived=True)
    def frame(cam_id,**kw):
        assert kw["require_all"] and kw["frames"]==3
        T=np.diag([1.,-1.,-1.,1.])
        T[:3,3]=[.28+.004*len(seen),0,.5+robot.safety_shield.table_z_m]
        meta=CameraFrameMeta(t_cam2base_flat16=T.ravel().tolist(),fx=300,fy=300,cx=80,cy=60)
        depth=np.full((120,160),.5,np.float32)
        depth[30:80,55:100]=.43
        return np.full((120,160,3),175,np.uint8),depth,meta
    published=[]
    bridge=NS(backend_name="mock",mock_sensors=True,read_joint_state=lambda:st,stream_joint_trajectory=travel,
              read_camera_fused=frame,write_obstacles=published.append)
    ctx=NS(profile=profile,bridge=bridge,belief=belief,execution_mode=ExecutionMode.SIM_RUN,
           cancel_event=threading.Event(),log_fn=lambda *_:None)
    views=[dict(q_rad=[a,.35,.37,0,0,0]) for a in [-.2,.2]]
    res=panoramic_scan_and_fuse(ctx,dict(viewpoints=views,settle_s=0,return_to_observe=False))
    assert res.ok,res.summary
    archive=scene_map.load_scan(robot,True)
    assert len(seen)==2 and len(published)==1
    assert archive["obstacles"]==published[0].model_dump(mode="json")
