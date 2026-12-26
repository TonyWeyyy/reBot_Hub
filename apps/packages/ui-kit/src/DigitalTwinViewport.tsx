import React, { useEffect, useRef, useState } from "react";
import { Camera, Columns2, EyeOff, PictureInPicture2 } from "lucide-react";
import * as THREE from "three";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import type {
  DigitalTwinTeleopV15Status,
  GraspCandidate,
  HubStateSnapshot,
  PalmFollowV14Status,
  TcpPivotStatus,
  TwinPointCloudResponse,
  TwinPoseFrame,
  TwinRehearsalFrame,
  UrdfMeshManifest,
  VisionGraspSessionState,
} from "@rebot/protocol-sdk";
import type { StudioThemePreset } from "./SafetyTopBar";

export interface TwinLayerVisibility {
  opticalAxis: boolean;
  opticalFrame: boolean;
  wristCom: boolean;
  pointcloud: boolean;
  grasps: boolean;
  path: boolean;
  obstacles: boolean;
  tracks: boolean;
  labels: boolean;
}

interface ClickedObjectPopover {
  objId: number;
  label: string;
  x: number;
  y: number;
}

interface DigitalTwinViewportProps {
  snapshot: HubStateSnapshot | null;
  replayJointsRad?: number[] | null;
  replayGripperDeg?: number | null;
  palmFollow?: PalmFollowV14Status | null;
  twinTeleop?: DigitalTwinTeleopV15Status | null;
  tcpPivot?: TcpPivotStatus | null;
  ghostJointsRad?: number[] | null;
  ghostGripperDeg?: number | null;
  ikTargetXyz?: [number, number, number] | null;
  pivotAnchorXyz?: [number, number, number] | null;
  pivotConeDeg?: number | null;
  cameraPipUrl?: string | null;
  cameraPipTitle?: string;
  livePoseClient?: {
    twinOwner?: boolean;
    notifyTwinForceRelease?: (err?: unknown) => void;
    twinOperator?: (action: "preview"|"release", payload?: {ik_target_xyz?:number[]; pivot_rpy_deg?:[number,number,number]}) => Promise<unknown>;
    sendTwinTeleopCommand?: (payload: {ik_target_xyz?: [number, number, number]; pivot_rpy_deg?: [number, number, number]}) => Promise<unknown>;
    subscribeTwinPose: (onFrame: (frame: TwinPoseFrame) => void, targetHz?: number) => () => void;
  } | null;
  onTwinModeChange?: (mode: "IK_3D" | "TCP_PIVOT" | "JOINT") => void;
  scanRequest?: number;
  pointCloudClient?: {
    getLatestScan?: () => Promise<TwinPointCloudResponse>;
    getTwinPointCloud: (maxPoints?: number) => Promise<TwinPointCloudResponse>;
  } | null;
  visionGraspSession?: VisionGraspSessionState | null;
  rehearsalPlaying?: boolean;
  rehearsalProgress?: number;
  rehearsalSpeed?: number;
  onRehearsalProgressChange?: (progress: number) => void;
  onSelectTargetObject?: (target: string, role: "pick" | "place" | "rehearse") => void;
  onSelectGraspCandidate?: (graspId: string) => void;
  displayHz?: number;
  height?: number | string;
  themePreset?: StudioThemePreset;
  overlayActions?: React.ReactNode;
  apiBaseUrl?: string;
}

const STL_GEOM_CACHE = new Map<string, Promise<THREE.BufferGeometry>>();

function decodeBase64Bytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    bytes[i] = bin.charCodeAt(i);
  }
  return bytes;
}

export function disposeObjectSubtree(obj: THREE.Object3D, skipSharedStl = true): void {
  obj.traverse((child) => {
    const mesh = child as THREE.Mesh | THREE.Line | THREE.Points;
    const geom = mesh.geometry as (THREE.BufferGeometry & { userData?: Record<string, unknown> }) | undefined;
    if (geom && (!skipSharedStl || !geom.userData?.isSharedStl)) {
      geom.dispose();
    }
    const mat = mesh.material;
    if (Array.isArray(mat)) {
      for (const m of mat) m?.dispose();
    } else if (mat) {
      mat.dispose();
    }
  });
}

function loadCachedStl(url: string): Promise<THREE.BufferGeometry> {
  const existing = STL_GEOM_CACHE.get(url);
  if (existing) return existing;
  const loader = new STLLoader();
  const promise = new Promise<THREE.BufferGeometry>((resolve, reject) => {
    loader.load(
      url,
      (geom) => {
        geom.computeVertexNormals();
        geom.userData = { ...(geom.userData || {}), isSharedStl: true };
        resolve(geom);
      },
      undefined,
      (err) => {
        STL_GEOM_CACHE.delete(url);
        reject(err);
      }
    );
  });
  STL_GEOM_CACHE.set(url, promise);
  return promise;
}

interface ArmRigHandle {
  showMarkers?: (layers: TwinLayerVisibility) => void;
  root: THREE.Group;
  applyJoints: (q: number[], gripperDeg?: number) => void;
}

export function buildUrdfCadRig(
  manifest: UrdfMeshManifest,
  apiBaseUrl: string,
  options: { isGhost?: boolean; ghostHex?: number; onProgress?: (succeeded: number, settled: number, total: number) => void }
): { rig: ArmRigHandle; cancel: () => void } {
  const isGhost = Boolean(options.isGhost);
  const ghostHex = options.ghostHex ?? 0x38bdf8;
  const root = new THREE.Group();
  // Exact URDF Z-up -> Three.js Y-up mapping: (x, y, z) -> (x, z, -y)
  root.rotation.x = -Math.PI / 2;

  const linkGroups = new Map<string, THREE.Group>();
  const ensureLink = (name: string): THREE.Group => {
    let grp = linkGroups.get(name);
    if (!grp) {
      grp = new THREE.Group();
      grp.name = name;
      linkGroups.set(name, grp);
    }
    return grp;
  };

  for (const lname of Object.keys(manifest.links)) {
    ensureLink(lname);
  }
  for (const j of manifest.joints) {
    ensureLink(j.parent);
    ensureLink(j.child);
  }

  const rootLinkGrp = ensureLink(manifest.root_link || "base_link");
  root.add(rootLinkGrp);

  const revoluteHandles: Array<{ idx: number; pivot: THREE.Group; axis: THREE.Vector3 }> = [];
  const prismaticHandles: Array<{ pivot: THREE.Group; axis: THREE.Vector3; lower: number; upper: number }> = [];

  for (const j of manifest.joints) {
    const parentGrp = ensureLink(j.parent);
    const childGrp = ensureLink(j.child);

    const originGrp = new THREE.Group();
    originGrp.position.set(j.xyz[0] || 0, j.xyz[1] || 0, j.xyz[2] || 0);
    originGrp.rotation.set(j.rpy[0] || 0, j.rpy[1] || 0, j.rpy[2] || 0, "ZYX");

    const pivotGrp = new THREE.Group();
    originGrp.add(pivotGrp);
    pivotGrp.add(childGrp);
    parentGrp.add(originGrp);

    const ax0 = j.axis?.[0] ?? 0;
    const ax1 = j.axis?.[1] ?? 0;
    const ax2 = j.axis?.[2] ?? 0;
    const axisVec = new THREE.Vector3(ax0, ax1, ax2);
    if (axisVec.lengthSq() < 1e-6) axisVec.set(0, 0, 1);
    axisVec.normalize();

    const jLow = j.name.toLowerCase();
    if (j.type === "revolute" || j.type === "continuous") {
      const m = j.name.match(/(\d+)$/);
      const idx = m ? Number(m[1]) - 1 : -1;
      if (idx >= 0 && idx < 6) {
        revoluteHandles.push({ idx, pivot: pivotGrp, axis: axisVec });
      }
    } else if (
      j.type === "prismatic" &&
      (jLow.includes("gripper") || jLow.includes("finger") || jLow.includes("joint_left") || jLow.includes("joint_right"))
    ) {
      prismaticHandles.push({
        pivot: pivotGrp,
        axis: axisVec,
        lower: Number.isFinite(j.lower) ? j.lower : 0,
        upper: Number.isFinite(j.upper) ? j.upper : 0.032,
      });
    }
  }

  const markers = new Map<keyof TwinLayerVisibility, THREE.Object3D>();
  const optical = linkGroups.get("cam_color_optical");
  const flange = linkGroups.get("link6");
  if (!isGhost && optical && flange && manifest.wrist_com_m) {
    const axis = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), .24, 0x06b6d4, .018, .009);
    const frame = new THREE.AxesHelper(.045);
    const com = new THREE.Mesh(new THREE.SphereGeometry(.006, 20, 14),
      new THREE.MeshBasicMaterial({ color: 0xff9b16, depthTest: false, transparent: true }));
    com.position.fromArray(manifest.wrist_com_m);
    com.renderOrder = 100;
    optical.add(axis, frame);
    flange.add(com);
    markers.set("opticalAxis", axis);
    markers.set("opticalFrame", frame);
    markers.set("wristCom", com);
    markers.forEach(o => { o.visible = false; });
  }

  const makeMaterial = (matName: string, rgba: [number, number, number, number]) => {
    if (isGhost) {
      return new THREE.MeshStandardMaterial({
        color: ghostHex,
        metalness: 0.25,
        roughness: 0.35,
        emissive: ghostHex,
        emissiveIntensity: 0.28,
        transparent: true,
        opacity: 0.34,
      });
    }
    const color = new THREE.Color(rgba[0] ?? 0.72, rgba[1] ?? 0.76, rgba[2] ?? 0.73);
    const low = matName.toLowerCase();
    const isMetal = low.includes("silver") || low.includes("cnc");
    const isMotor = low.includes("motor") || low.includes("base");
    const isGreen = low.includes("green") || low.includes("seeed");
    const isTpu = low.includes("tpu") || low.includes("soft");
    return new THREE.MeshStandardMaterial({
      color,
      metalness: isMetal ? 0.68 : isMotor ? 0.44 : isGreen ? 0.14 : isTpu ? 0.08 : 0.22,
      roughness: isMetal ? 0.28 : isMotor ? 0.38 : isGreen ? 0.34 : isTpu ? 0.52 : 0.42,
    });
  };

  let cancelled = false;
  const allVisuals: Array<{ linkName: string; vis: UrdfMeshManifest["links"][string][number] }> = [];
  for (const [lname, visuals] of Object.entries(manifest.links)) {
    for (const vis of visuals) {
      allVisuals.push({ linkName: lname, vis });
    }
  }

  let succeededCount = 0;
  let settledCount = 0;
  const totalCount = allVisuals.length;
  const base = apiBaseUrl.replace(/\/$/, "");

  for (const { linkName, vis } of allVisuals) {
    const fullUrl = vis.url.startsWith("http") ? vis.url : `${base}${vis.url}`;
    const targetLink = ensureLink(linkName);
    void (vis.box_size_m ? Promise.resolve(new THREE.BoxGeometry(...vis.box_size_m)) : loadCachedStl(fullUrl))
      .then((geom) => {
        if (cancelled) return;
        const mesh = new THREE.Mesh(geom, makeMaterial(vis.material_name, vis.rgba));
        mesh.position.set(vis.xyz[0] || 0, vis.xyz[1] || 0, vis.xyz[2] || 0);
        mesh.rotation.set(vis.rpy[0] || 0, vis.rpy[1] || 0, vis.rpy[2] || 0, "ZYX");
        mesh.scale.set(vis.scale[0] || 1, vis.scale[1] || 1, vis.scale[2] || 1);
        if (!isGhost) {
          mesh.castShadow = true;
          mesh.receiveShadow = true;
        }
        targetLink.add(mesh);
        succeededCount += 1;
        settledCount += 1;
        options.onProgress?.(succeededCount, settledCount, totalCount);
      })
      .catch(() => {
        if (cancelled) return;
        settledCount += 1;
        options.onProgress?.(succeededCount, settledCount, totalCount);
      });
  }

  const applyJoints = (q: number[], gripperDeg = 200) => {
    for (const h of revoluteHandles) {
      h.pivot.setRotationFromAxisAngle(h.axis, q[h.idx] || 0);
    }
    const closed = manifest.gripper_closed_deg ?? 5;
    const spanDeg = (manifest.gripper_open_deg ?? 285) - closed;
    const openRatio = Math.max(0, Math.min(1, (gripperDeg - closed) / Math.max(1e-6, spanDeg)));
    for (const p of prismaticHandles) {
      const span = Math.abs(p.upper - p.lower) > 1e-4 ? p.upper - p.lower : 0.028;
      const d = p.upper <= 0 && p.lower < 0 ? p.upper - Math.abs(span) * openRatio : p.lower + span * openRatio;
      p.pivot.position.copy(p.axis).multiplyScalar(d);
    }
  };

  return {
    rig: { root, applyJoints, showMarkers: flags => markers.forEach((o,key) => { o.visible = flags[key]; }) },
    cancel: () => {
      cancelled = true;
    },
  };
}

function buildIndustrialArmRig(
  bodyHex: number,
  housingHex: number,
  accentHex: number,
  opacity: number
): ArmRigHandle {
  const root = new THREE.Group();
  const isGhost = opacity < 1;

  const bodyMat = new THREE.MeshStandardMaterial({
    color: bodyHex,
    metalness: 0.22,
    roughness: 0.34,
    transparent: isGhost,
    opacity,
  });
  const housingMat = new THREE.MeshStandardMaterial({
    color: housingHex,
    metalness: 0.58,
    roughness: 0.26,
    transparent: isGhost,
    opacity,
  });
  const accentMat = new THREE.MeshStandardMaterial({
    color: accentHex,
    metalness: 0.42,
    roughness: 0.24,
    emissive: isGhost ? accentHex : 0x000000,
    emissiveIntensity: isGhost ? 0.28 : 0,
    transparent: isGhost,
    opacity,
  });
  const padMat = new THREE.MeshStandardMaterial({
    color: 0x1e293b,
    metalness: 0.12,
    roughness: 0.72,
    transparent: isGhost,
    opacity,
  });

  const makeMesh = (geom: THREE.BufferGeometry, mat: THREE.Material) => {
    const m = new THREE.Mesh(geom, mat);
    if (!isGhost) {
      m.castShadow = true;
      m.receiveShadow = true;
    }
    return m;
  };

  const flange = makeMesh(new THREE.CylinderGeometry(0.082, 0.088, 0.016, 40), housingMat);
  flange.position.y = 0.008;
  root.add(flange);

  const baseBody = makeMesh(new THREE.CylinderGeometry(0.056, 0.068, 0.072, 36), bodyMat);
  baseBody.position.y = 0.052;
  root.add(baseBody);

  const baseRing = makeMesh(new THREE.CylinderGeometry(0.059, 0.059, 0.006, 36), accentMat);
  baseRing.position.y = 0.084;
  root.add(baseRing);

  const j1 = new THREE.Group();
  j1.position.y = 0.088;
  root.add(j1);
  const turret = makeMesh(new THREE.CylinderGeometry(0.048, 0.054, 0.052, 32), housingMat);
  turret.position.y = 0.026;
  j1.add(turret);

  const j2 = new THREE.Group();
  j2.position.y = 0.052;
  j1.add(j2);
  const shMotor = makeMesh(new THREE.CylinderGeometry(0.041, 0.041, 0.084, 32), housingMat);
  shMotor.rotation.x = Math.PI / 2;
  j2.add(shMotor);
  const shCollar = makeMesh(new THREE.CylinderGeometry(0.043, 0.043, 0.009, 32), accentMat);
  shCollar.rotation.x = Math.PI / 2;
  shCollar.position.z = 0.036;
  j2.add(shCollar);

  const link2 = makeMesh(new THREE.CylinderGeometry(0.024, 0.031, 0.235, 28), bodyMat);
  link2.position.y = 0.12;
  j2.add(link2);

  const j3 = new THREE.Group();
  j3.position.y = 0.24;
  j2.add(j3);
  const elMotor = makeMesh(new THREE.CylinderGeometry(0.036, 0.036, 0.076, 28), housingMat);
  elMotor.rotation.x = Math.PI / 2;
  j3.add(elMotor);
  const elCollar = makeMesh(new THREE.CylinderGeometry(0.038, 0.038, 0.008, 28), accentMat);
  elCollar.rotation.x = Math.PI / 2;
  elCollar.position.z = 0.032;
  j3.add(elCollar);

  const link3 = makeMesh(new THREE.CylinderGeometry(0.019, 0.025, 0.205, 24), bodyMat);
  link3.position.y = 0.105;
  j3.add(link3);

  const j4 = new THREE.Group();
  j4.position.y = 0.21;
  j3.add(j4);
  const w4Motor = makeMesh(new THREE.CylinderGeometry(0.026, 0.026, 0.056, 24), housingMat);
  w4Motor.rotation.x = Math.PI / 2;
  j4.add(w4Motor);
  const link4 = makeMesh(new THREE.CylinderGeometry(0.017, 0.019, 0.068, 20), bodyMat);
  link4.position.y = 0.036;
  j4.add(link4);

  const j5 = new THREE.Group();
  j5.position.y = 0.072;
  j4.add(j5);
  const w5Motor = makeMesh(new THREE.CylinderGeometry(0.023, 0.023, 0.044, 24), housingMat);
  j5.add(w5Motor);
  const w5Ring = makeMesh(new THREE.CylinderGeometry(0.0245, 0.0245, 0.005, 24), accentMat);
  w5Ring.position.y = 0.018;
  j5.add(w5Ring);

  const j6 = new THREE.Group();
  j6.position.y = 0.036;
  j5.add(j6);

  const camBody = makeMesh(new THREE.BoxGeometry(0.024, 0.022, 0.076), housingMat);
  camBody.position.set(0.026, 0.004, 0);
  j6.add(camBody);
  const lensL = makeMesh(new THREE.CylinderGeometry(0.0045, 0.0045, 0.004, 16), accentMat);
  lensL.rotation.z = Math.PI / 2;
  lensL.position.set(0.039, 0.004, -0.02);
  const lensR = lensL.clone();
  lensR.position.z = 0.02;
  j6.add(lensL, lensR);

  const palm = makeMesh(new THREE.BoxGeometry(0.032, 0.028, 0.088), housingMat);
  palm.position.y = 0.018;
  j6.add(palm);

  const fingerL = new THREE.Group();
  const fingerR = new THREE.Group();
  const fGeom = new THREE.BoxGeometry(0.018, 0.066, 0.012);
  const pGeom = new THREE.BoxGeometry(0.016, 0.042, 0.004);

  const fLMesh = makeMesh(fGeom, bodyMat);
  const pLMesh = makeMesh(pGeom, padMat);
  pLMesh.position.set(0, 0.01, 0.007);
  fingerL.add(fLMesh, pLMesh);
  fingerL.position.set(0, 0.06, -0.028);

  const fRMesh = makeMesh(fGeom, bodyMat);
  const pRMesh = makeMesh(pGeom, padMat);
  pRMesh.position.set(0, 0.01, -0.007);
  fingerR.add(fRMesh, pRMesh);
  fingerR.position.set(0, 0.06, 0.028);

  j6.add(fingerL, fingerR);

  const applyJoints = (q: number[], gripperDeg = 200) => {
    j1.rotation.y = -(q[0] || 0);
    j2.rotation.z = -(q[1] || 0) - 0.15;
    j3.rotation.z = -(q[2] || 0) + 1.1;
    j4.rotation.z = -(q[3] || 0);
    j5.rotation.y = q[4] || 0;
    j6.rotation.x = q[5] || 0;
    const openRatio = Math.max(0.15, Math.min(1.0, (gripperDeg - 5) / 280));
    const offset = 0.011 + 0.031 * openRatio;
    fingerL.position.z = -offset;
    fingerR.position.z = offset;
  };

  return { root, applyJoints };
}

function buildCandidateGripperGroup(
  cand: GraspCandidate,
  isSelected: boolean,
  isHovered: boolean
): { group: THREE.Group; interactiveMeshes: THREE.Object3D[] } {
  const group = new THREE.Group();
  const hw = Math.max(0.01, Math.min(0.048, (cand.width_m || 0.05) * 0.5));
  const tThick = isSelected ? 0.006 : 0.0048;
  const hThick = isSelected ? 0.011 : 0.0085;
  const dFinger = 0.038;
  const palmX = -0.022;
  const stemLen = 0.038;

  const colorHex = isSelected ? 0x10b981 : isHovered ? 0x38bdf8 : 0x6366f1;
  const mat = new THREE.MeshStandardMaterial({
    color: colorHex,
    emissive: colorHex,
    emissiveIntensity: isSelected ? 0.42 : isHovered ? 0.35 : 0.14,
    roughness: 0.3,
    metalness: 0.2,
    transparent: true,
    opacity: isSelected ? 0.94 : isHovered ? 0.85 : 0.34,
    depthWrite: isSelected,
  });

  const interactiveMeshes: THREE.Object3D[] = [];
  // Gripper local axes match AnyGrasp / GraspNet / OBB: X=approach, Y=open, Z=height
  const addBar = (sx: number, sy: number, sz: number, px: number, py: number, pz: number) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat);
    m.position.set(px, py, pz);
    m.userData = {
      kind: "grasp",
      graspId: cand.grasp_id,
      score: cand.score,
      layer: cand.planner_layer,
    };
    group.add(m);
    interactiveMeshes.push(m);
  };

  addBar(dFinger, tThick, hThick, palmX + dFinger * 0.5, -(hw + tThick * 0.5), 0);
  addBar(dFinger, tThick, hThick, palmX + dFinger * 0.5, hw + tThick * 0.5, 0);
  addBar(0.009, 2 * (hw + tThick), hThick, palmX - 0.0045, 0, 0);
  addBar(stemLen, 0.008, 0.008, palmX - 0.009 - stemLen * 0.5, 0, 0);

  group.position.set(cand.grasp_pos_m[0], cand.grasp_pos_m[1], cand.grasp_pos_m[2]);
  const [qw, qx, qy, qz] = cand.quat_wxyz;
  group.quaternion.set(qx, qy, qz, qw);
  return { group, interactiveMeshes };
}

function sampleRehearsalAtTime(
  frames: TwinRehearsalFrame[],
  tSec: number
): { q: number[]; grip: number; tcp: [number, number, number]; holding: boolean; stage: string } {
  if (frames.length === 1) {
    const f = frames[0];
    return {
      q: f.q_rad,
      grip: f.gripper_deg,
      tcp: f.tcp_pos_m,
      holding: f.holding,
      stage: f.stage,
    };
  }
  const tClamped = Math.max(frames[0].t_s, Math.min(frames[frames.length - 1].t_s, tSec));
  let idx = 0;
  while (idx < frames.length - 2 && frames[idx + 1].t_s < tClamped) {
    idx += 1;
  }
  const fa = frames[idx];
  const fb = frames[idx + 1];
  const span = Math.max(1e-4, fb.t_s - fa.t_s);
  const alpha = Math.max(0, Math.min(1, (tClamped - fa.t_s) / span));
  const q = [0, 1, 2, 3, 4, 5].map((i) => (fa.q_rad[i] ?? 0) + ((fb.q_rad[i] ?? 0) - (fa.q_rad[i] ?? 0)) * alpha);
  const grip = fa.gripper_deg + (fb.gripper_deg - fa.gripper_deg) * alpha;
  const tcp: [number, number, number] = [
    fa.tcp_pos_m[0] + (fb.tcp_pos_m[0] - fa.tcp_pos_m[0]) * alpha,
    fa.tcp_pos_m[1] + (fb.tcp_pos_m[1] - fa.tcp_pos_m[1]) * alpha,
    fa.tcp_pos_m[2] + (fb.tcp_pos_m[2] - fa.tcp_pos_m[2]) * alpha,
  ];
  return {
    q,
    grip,
    tcp,
    holding: alpha >= 0.5 ? fb.holding : fa.holding,
    stage: alpha >= 0.5 ? fb.stage : fa.stage,
  };
}

function robotToThree(p: [number, number, number]): THREE.Vector3 {
  return new THREE.Vector3(p[0], p[2], -p[1]);
}

const STUDIO_THEMES: Record<
  StudioThemePreset,
  {
    bg: number;
    floorHex: number;
    gridMajor: number;
    gridMinor: number;
    wsColor: number;
    armBody: number;
    armHousing: number;
    armAccent: number;
    shadow: number;
  }
> = {
  crystal: {
    bg: 0xfafafa,
    floorHex: 0xf4f4f5,
    gridMajor: 0xd4d4d8,
    gridMinor: 0xe8e8ec,
    wsColor: 0x1a73e8,
    armBody: 0xf5f5f7,
    armHousing: 0x27272a,
    armAccent: 0x1a73e8,
    shadow: 0x4285f4,
  },
  alabaster: {
    bg: 0xf5f2eb,
    floorHex: 0xefeae0,
    gridMajor: 0xd6cfc2,
    gridMinor: 0xe7e1d6,
    wsColor: 0xa84830,
    armBody: 0xfaf7f0,
    armHousing: 0x44403c,
    armAccent: 0xa84830,
    shadow: 0xd97706,
  },
  obsidian: {
    bg: 0x0b0c10,
    floorHex: 0x101116,
    gridMajor: 0x27272f,
    gridMinor: 0x18181f,
    wsColor: 0x6ea0f7,
    armBody: 0xd4d4dc,
    armHousing: 0x272730,
    armAccent: 0x6ea0f7,
    shadow: 0x58b4e6,
  },
};

type CamViewMode = "pip" | "split" | "hidden";

export const DigitalTwinViewport: React.FC<DigitalTwinViewportProps> = ({
  snapshot,
  replayJointsRad = null,
  replayGripperDeg = null,
  palmFollow = null,
  twinTeleop = null,
  tcpPivot = null,
  ghostJointsRad = null,
  ghostGripperDeg = null,
  ikTargetXyz = null,
  pivotAnchorXyz = null,
  pivotConeDeg = null,
  cameraPipUrl = null,
  cameraPipTitle,
  livePoseClient = null,
  pointCloudClient = null,
  scanRequest = 0,
  visionGraspSession = null,
  rehearsalPlaying = false,
  rehearsalProgress = 0,
  rehearsalSpeed = 1,
  onRehearsalProgressChange,
  onSelectTargetObject,
  onSelectGraspCandidate,
  onTwinModeChange,
  displayHz = 60,
  height = 540,
  themePreset = "crystal",
  overlayActions,
  apiBaseUrl = "",
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const labelsContainerRef = useRef<HTMLDivElement | null>(null);
  const fpsBadgeRef = useRef<HTMLSpanElement | null>(null);
  const [useCadStl, setUseCadStl] = useState(true);
  const [cadManifest, setCadManifest] = useState<UrdfMeshManifest | null>(null);
  const [cadProgress, setCadProgress] = useState<{ loaded: number; total: number }>({ loaded: 0, total: 0 });
  const [camViewMode, setCamViewMode] = useState<CamViewMode>("hidden");
  const prevVgActiveRef = useRef(false);
  useEffect(() => {
    const vgActive = Boolean(visionGraspSession?.active);
    if (vgActive && !prevVgActiveRef.current) {
      setCamViewMode("pip");
    }
    prevVgActiveRef.current = vgActive;
  }, [visionGraspSession?.active]);
  const [layers, setLayers] = useState<TwinLayerVisibility>({
    opticalAxis: false,
    opticalFrame: false,
    wristCom: false,
    pointcloud: true,
    grasps: true,
    path: true,
    obstacles: true,
    tracks: true,
    labels: true,
  });
  const [viewSource, setViewSource] = useState<"live"|"scan"|"obstacles">("live");
  const [scanNote, setScanNote] = useState("");
  const archiveRef = useRef<TwinPointCloudResponse | null>(null);
  const viewRef = useRef(viewSource);
  const [refreshScan, setRefreshScan] = useState(0);
  useEffect(() => {
    if (scanRequest) { setViewSource("scan"); setRefreshScan(scanRequest); }
  }, [scanRequest]);
  useEffect(() => {
    viewRef.current = viewSource;
    archiveRef.current = null;
    setLayers(old=>({...old,pointcloud:viewSource!=="obstacles",obstacles:true}));
    if(viewSource!=="scan") return;
    let active=true;
    setScanNote("正在读取最近扫描…");
    void pointCloudClient?.getLatestScan?.().then(data=>{
      if(!active) return;
      if(!data.ok){ setScanNote("尚无成功扫描，请先执行全景扫描"); return; }
      archiveRef.current=data;
      setScanNote((data.source==="simulation_scan"?"模拟":"历史")+" · "+new Date(data.timestamp*1000).toLocaleString()+" · 蓝点为视点，灰格为未覆盖区 · 仅供回看");
    }).catch(()=>{if(active) setScanNote("读取失败，请重试");});
    return ()=>{active=false;};
  },[viewSource,pointCloudClient,refreshScan]);
  const [pcCount, setPcCount] = useState<number>(0);
  const [hoveredGraspId, setHoveredGraspId] = useState<string | null>(null);
  const [clickedPopover, setClickedPopover] = useState<ClickedObjectPopover | null>(null);

  const livePoseRef = useRef<{ frame: TwinPoseFrame | null; rxTsMs: number }>({
    frame: null,
    rxTsMs: 0,
  });

  const rehearsalProgressRef = useRef<number>(rehearsalProgress);
  if (!rehearsalPlaying || Math.abs(rehearsalProgress - rehearsalProgressRef.current) > 0.04) {
    rehearsalProgressRef.current = rehearsalProgress;
  }

  const callbacksRef = useRef({
    onRehearsalProgressChange,
    onSelectTargetObject,
    onSelectGraspCandidate,
  });
  callbacksRef.current = {
    onRehearsalProgressChange,
    onSelectTargetObject,
    onSelectGraspCandidate,
  };

  const stateRef = useRef({
    snapshot,
    replay: replayJointsRad,
    replayGripper: replayGripperDeg,
    palmFollow,
    twinTeleop,
    tcpPivot,
    ghostJoints: ghostJointsRad,
    ghostGripper: ghostGripperDeg,
    ikTarget: ikTargetXyz,
    pivotAnchor: pivotAnchorXyz,
    pivotConeDeg,
    displayHz,
    layers,
    visionGraspSession,
    rehearsalPlaying,
    rehearsalSpeed,
    hoveredGraspId,
  });
  stateRef.current = {
    snapshot,
    replay: replayJointsRad,
    replayGripper: replayGripperDeg,
    palmFollow,
    twinTeleop,
    tcpPivot,
    ghostJoints: ghostJointsRad,
    ghostGripper: ghostGripperDeg,
    ikTarget: ikTargetXyz,
    pivotAnchor: pivotAnchorXyz,
    pivotConeDeg,
    displayHz,
    layers,
    visionGraspSession,
    rehearsalPlaying,
    rehearsalSpeed,
    hoveredGraspId,
  };

  useEffect(() => {
    if (!livePoseClient || replayJointsRad !== null) {
      livePoseRef.current.frame = null;
      return;
    }
    const targetHz = Math.min(120, Math.max(60, Math.round(displayHz || 60)));
    return livePoseClient.subscribeTwinPose((frame) => {
      livePoseRef.current.frame = frame;
      livePoseRef.current.rxTsMs = performance.now();
    }, targetHz);
  }, [livePoseClient, displayHz, replayJointsRad !== null]);

  const profileId = snapshot?.profile_id || "default";

  useEffect(() => {
    let alive = true;
    const base = apiBaseUrl.replace(/\/$/, "");
    setCadManifest(null);
    void fetch(`${base}/api/urdf/meshes`, { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((data: UrdfMeshManifest | null) => {
        if (alive && data?.ok && data.mesh_count > 0) {
          setCadManifest(data);
        }
      })
      .catch(() => {
        /* fallback cleanly to procedural arm rig */
      });
    return () => {
      alive = false;
    };
  }, [apiBaseUrl, profileId, snapshot?.assembly_hash]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const paletteCfg = STUDIO_THEMES[themePreset] || STUDIO_THEMES.crystal;
    const isLight = themePreset !== "obsidian";

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(paletteCfg.bg);
    scene.fog = new THREE.FogExp2(paletteCfg.bg, isLight ? 0.14 : 0.26);

    const camera = new THREE.PerspectiveCamera(40, el.clientWidth / Math.max(1, el.clientHeight), 0.02, 12);
    camera.position.set(0.86, 0.64, 0.82);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(el.clientWidth, el.clientHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = isLight ? 1.08 : 1.04;
    el.innerHTML = "";
    el.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0.18, 0.22, 0);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;

    const hemi = new THREE.HemisphereLight(0xffffff, isLight ? 0xdbe4f0 : 0x1a1c26, isLight ? 1.15 : 0.72);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfffdf9, isLight ? 1.5 : 1.4);
    keyLight.position.set(1.3, 2.4, 1.15);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.width = 1024;
    keyLight.shadow.mapSize.height = 1024;
    keyLight.shadow.camera.near = 0.2;
    keyLight.shadow.camera.far = 6;
    keyLight.shadow.camera.left = -0.9;
    keyLight.shadow.camera.right = 0.9;
    keyLight.shadow.camera.top = 0.9;
    keyLight.shadow.camera.bottom = -0.9;
    keyLight.shadow.bias = -0.0005;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(paletteCfg.armAccent, isLight ? 0.42 : 0.7);
    rimLight.position.set(-1.2, 0.95, -1.1);
    scene.add(rimLight);

    const shadowFloor = new THREE.Mesh(
      new THREE.CircleGeometry(1.1, 64),
      new THREE.ShadowMaterial({ opacity: isLight ? 0.14 : 0.32 })
    );
    shadowFloor.rotation.x = -Math.PI / 2;
    shadowFloor.position.y = 0.0005;
    shadowFloor.receiveShadow = true;
    scene.add(shadowFloor);

    const grid = new THREE.GridHelper(1.4, 28, paletteCfg.gridMajor, paletteCfg.gridMinor);
    scene.add(grid);

    for (const r of [0.22, 0.38, 0.54]) {
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(r - 0.0018, r, 72),
        new THREE.MeshBasicMaterial({
          color: paletteCfg.gridMajor,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.45,
        })
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.001;
      scene.add(ring);
    }

    const wsBoxGeo = new THREE.BoxGeometry(0.38, 0.63, 0.76);
    const wsBox = new THREE.LineSegments(
      new THREE.EdgesGeometry(wsBoxGeo),
      new THREE.LineBasicMaterial({ color: paletteCfg.wsColor, transparent: true, opacity: isLight ? 0.16 : 0.22 })
    );
    wsBoxGeo.dispose();
    wsBox.position.set(0.27, 0.335, 0);
    scene.add(wsBox);
    // Base (x, y, z) maps to Three (x, z, -y). This boundary applies to every link.
    const rightWall = new THREE.Mesh(
      new THREE.PlaneGeometry(1.7, 0.9),
      new THREE.MeshBasicMaterial({color: 0xf04a52, transparent: true, opacity: 0.085,
                                   side: THREE.DoubleSide, depthWrite: false})
    );
    rightWall.position.set(0, .45, .34);
    rightWall.visible = false;
    rightWall.add(new THREE.LineSegments(new THREE.EdgesGeometry(rightWall.geometry),
      new THREE.LineBasicMaterial({ color: 0xef4444, transparent: true, opacity: .78 })));
    scene.add(rightWall);

    const procLiveArm = buildIndustrialArmRig(paletteCfg.armBody, paletteCfg.armHousing, paletteCfg.armAccent, 1.0);
    const procShadowArm = buildIndustrialArmRig(paletteCfg.shadow, paletteCfg.shadow, paletteCfg.shadow, 0.36);
    procShadowArm.root.visible = false;
    scene.add(procLiveArm.root);
    scene.add(procShadowArm.root);

    let cadLive: { rig: ArmRigHandle; cancel: () => void } | null = null;
    let cadShadow: { rig: ArmRigHandle; cancel: () => void } | null = null;
    let cadReady = false;

    if (useCadStl && cadManifest?.ok) {
      cadLive = buildUrdfCadRig(cadManifest, apiBaseUrl, {
        isGhost: false,
        onProgress: (succeeded, _settled, total) => {
          setCadProgress({ loaded: succeeded, total });
          if (succeeded >= Math.min(3, total)) {
            cadReady = true;
            procLiveArm.root.visible = false;
            if (cadLive) cadLive.rig.root.visible = true;
          }
        },
      });
      cadLive.rig.root.visible = false;
      scene.add(cadLive.rig.root);

      cadShadow = buildUrdfCadRig(cadManifest, apiBaseUrl, {
        isGhost: true,
        ghostHex: paletteCfg.shadow,
      });
      cadShadow.rig.root.visible = false;
      scene.add(cadShadow.rig.root);
    }

    // Unified robot base-frame group (URDF Z-up -> Three Y-up via rotation.x = -pi/2)
    const robotWorldGroup = new THREE.Group();
    robotWorldGroup.rotation.x = -Math.PI / 2;
    scene.add(robotWorldGroup);

    const worldGroup = new THREE.Group();
    robotWorldGroup.add(worldGroup);

    // Real colored RGB-D point cloud in robot base frame
    const pcGeom = new THREE.BufferGeometry();
    const pcMat = new THREE.PointsMaterial({
      size: 0.0058,
      vertexColors: true,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.92,
    });
    const pcPoints = new THREE.Points(pcGeom, pcMat);
    pcPoints.frustumCulled = false;
    pcPoints.visible = false;
    robotWorldGroup.add(pcPoints);

    // Virtual carried object during Twin rehearsal or live held_object
    const carriedMesh = new THREE.Mesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({
        color: 0x38bdf8,
        emissive: 0x0284c7,
        emissiveIntensity: 0.35,
        transparent: true,
        opacity: 0.62,
        roughness: 0.25,
      })
    );
    carriedMesh.visible = false;
    robotWorldGroup.add(carriedMesh);

    const palmGroup = new THREE.Group();
    const palmCore = new THREE.Mesh(
      new THREE.SphereGeometry(0.034, 24, 24),
      new THREE.MeshStandardMaterial({
        color: 0x10b981,
        emissive: 0x059669,
        emissiveIntensity: 0.45,
        roughness: 0.25,
        metalness: 0.15,
      })
    );
    palmCore.castShadow = true;
    const palmHalo = new THREE.Mesh(
      new THREE.RingGeometry(0.044, 0.052, 32),
      new THREE.MeshBasicMaterial({ color: 0x34d399, side: THREE.DoubleSide, transparent: true, opacity: 0.72 })
    );
    palmHalo.rotation.x = -Math.PI / 2;
    palmGroup.add(palmCore, palmHalo);
    palmGroup.visible = false;
    scene.add(palmGroup);

    const aimRayGeom = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0.3, 0.2, 0)]);
    const aimRayLine = new THREE.Line(
      aimRayGeom,
      new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.85 })
    );
    aimRayLine.visible = false;
    scene.add(aimRayLine);

    const ikGroup = new THREE.Group();
    const ikSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.026, 24, 24),
      new THREE.MeshStandardMaterial({
        color: 0xf97316,
        emissive: 0xea580c,
        emissiveIntensity: 0.45,
        roughness: 0.25,
        metalness: 0.1,
      })
    );
    const ikWire = new THREE.Mesh(
      new THREE.SphereGeometry(0.036, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0xfdba74, wireframe: true, transparent: true, opacity: 0.5 })
    );
    ikGroup.add(ikSphere, ikWire);
    ikGroup.visible = false;
    scene.add(ikGroup);

    // Robot axes (X,Y,Z) map to Three (X,Z,-Y). Rotation is relative to the captured tool frame.
    const handle = new THREE.Object3D();
    scene.add(handle);
    const gizmo = new TransformControls(camera, renderer.domElement);
    gizmo.setSize(0.95);
    gizmo.setSpace("local");
    scene.add(gizmo.getHelper());
    const baseRot = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1,0,0), -Math.PI/2);
    const anchorRot = baseRot.clone();
    const previewLine = new THREE.Line(new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({color:0x22d3ee,depthTest:false,transparent:true,opacity:.9}));
    previewLine.renderOrder = 12;
    scene.add(previewLine);
    let lastPathSig = "";
    let lastEdit = 0;
    let gizmoMoved = false;
    const _scratchMat4 = new THREE.Matrix4();
    const _scratchQuat = new THREE.Quaternion();
    const _scratchEuler = new THREE.Euler(0, 0, 0, "ZYX");
    const _scratchInvAnchor = new THREE.Quaternion();
    const _escHtml = (s: string) =>
      s.replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c] || c));
    const editHandle = () => {
      if (!gizmo.object) return;
      const isReal = stateRef.current.snapshot?.backend === "real";
      const p = handle.position;
      _scratchInvAnchor.copy(anchorRot).invert().multiply(handle.quaternion);
      _scratchEuler.setFromQuaternion(_scratchInvAnchor, "ZYX");
      const rpy: [number,number,number] = [_scratchEuler.x*180/Math.PI,_scratchEuler.y*180/Math.PI,_scratchEuler.z*180/Math.PI];
      const edit = gizmo.mode === "rotate" ? {pivot_rpy_deg:rpy} : {mode:"IK_3D" as const, ik_target_xyz:[p.x,-p.z,p.y] as [number,number,number]};
      if (isReal) {
        if (!livePoseClient?.twinOwner) return;
        void livePoseClient.twinOperator?.("preview", edit).catch((err: unknown) => {
          const msg = err instanceof Error ? err.message : String(err || "IK 预演受阻");
          if (typeof window !== "undefined") {
            window.dispatchEvent(new CustomEvent("rebot:twin-preview-warning", { detail: msg }));
          }
        });
      } else {
        void livePoseClient?.sendTwinTeleopCommand?.(edit).catch(() => undefined);
      }
    };
    gizmo.addEventListener("dragging-changed", ev => { controls.enabled = !ev.value; });
    gizmo.addEventListener("objectChange", () => {
      gizmoMoved = true;
      if (performance.now()-lastEdit >= 40) {lastEdit=performance.now(); editHandle();}
    });
    gizmo.addEventListener("mouseUp", () => {
      if (!gizmoMoved) return;
      gizmoMoved = false;
      if (stateRef.current.twinTeleop?.operator_live && !stateRef.current.twinTeleop?.armed) return;
      editHandle();
    });

    const pivotGroup = new THREE.Group();
    const pivotCore = new THREE.Mesh(
      new THREE.SphereGeometry(0.016, 20, 20),
      new THREE.MeshStandardMaterial({
        color: 0x06b6d4,
        emissive: 0x0891b2,
        emissiveIntensity: 0.55,
        roughness: 0.2,
        metalness: 0.2,
      })
    );
    const pivotHalo = new THREE.Mesh(
      new THREE.SphereGeometry(0.032, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0x22d3ee, wireframe: true, transparent: true, opacity: 0.45 })
    );
    const pivotAxes = new THREE.AxesHelper(0.075);
    const pivotConeGeom = new THREE.ConeGeometry(0.045, 0.11, 20, 1, true);
    pivotConeGeom.translate(0, 0.055, 0);
    pivotConeGeom.rotateZ(-Math.PI / 2);
    const pivotCone = new THREE.Mesh(
      pivotConeGeom,
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.28 })
    );
    pivotGroup.add(pivotCore, pivotHalo, pivotAxes, pivotCone);
    pivotGroup.visible = false;
    scene.add(pivotGroup);

    const pivotActualMat = new THREE.MeshBasicMaterial({ color: 0x10b981 });
    const pivotActualDot = new THREE.Mesh(new THREE.SphereGeometry(0.0085, 16, 16), pivotActualMat);
    pivotActualDot.visible = false;
    scene.add(pivotActualDot);

    const pivotDriftPositions = new Float32Array(6);
    const pivotDriftGeom = new THREE.BufferGeometry();
    pivotDriftGeom.setAttribute("position", new THREE.BufferAttribute(pivotDriftPositions, 3));
    const pivotDriftLine = new THREE.Line(
      pivotDriftGeom,
      new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.9 })
    );
    pivotDriftLine.visible = false;
    scene.add(pivotDriftLine);

    const PIVOT_TRAIL_MAX = 120;
    const pivotTrailPositions = new Float32Array(PIVOT_TRAIL_MAX * 3);
    const pivotTrailGeom = new THREE.BufferGeometry();
    pivotTrailGeom.setAttribute("position", new THREE.BufferAttribute(pivotTrailPositions, 3));
    pivotTrailGeom.setDrawRange(0, 0);
    const pivotTrailLine = new THREE.Line(
      pivotTrailGeom,
      new THREE.LineBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.72 })
    );
    pivotTrailLine.visible = false;
    scene.add(pivotTrailLine);
    let pivotTrailCount = 0;
    let lastPivotAnchorKey = "";

    let interactiveGraspMeshes: THREE.Object3D[] = [];
    let interactiveObjectMeshes: THREE.Object3D[] = [];
    let labelAnchors: Array<{ objId: number; label: string; conf: number; role: "pick" | "place" | "idle"; basePos: [number, number, number]; topOffset: number }> = [];

    let rafId = 0;
    let shadowIdx = 0;
    let lastTick = performance.now();
    let prevFrameMs = performance.now();
    let fpsAccumFrames = 0;
    let fpsLastReportMs = performance.now();
    let lastWorldCheckMs = 0;
    let lastWorldKey = "";
    let lastLabelSyncMs = 0;
    let lastProgressEmitMs = 0;
    let lastPointCloudFetchMs = 0;
    let pcFetchInFlight = false;
    let lastPcSceneSig = "";
    let lastPcSource = "";
    let isViewportVisible = true;
    let disposed = false;

    const smoothQ = [-0.43, 0.34, 0.37, 0.09, 0.0, 0.0];
    let qInitialized = false;
    let smoothGrip = 240;
    const smoothPalmPos = new THREE.Vector3();
    let palmInitialized = false;
    const smoothRayStart = new THREE.Vector3();
    const smoothRayEnd = new THREE.Vector3();
    let rayInitialized = false;
    const smoothIkPos = new THREE.Vector3();
    let ikInitialized = false;
    const smoothPivotPos = new THREE.Vector3();
    let pivotInitialized = false;

    // 3D Raycast click & hover interaction
    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2();
    let downPt: { x: number; y: number } | null = null;
    let lastHoverEmitMs = 0;

    const computeNdc = (ev: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointerNdc.x = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
      pointerNdc.y = -((ev.clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1;
      return rect;
    };

    const onPointerDown = (ev: PointerEvent) => {
      if (ev.button !== 0) return;
      downPt = { x: ev.clientX, y: ev.clientY };
    };

    const onPointerMove = (ev: PointerEvent) => {
      const now = performance.now();
      if (now - lastHoverEmitMs < 60) return;
      lastHoverEmitMs = now;
      if (interactiveGraspMeshes.length === 0) {
        renderer.domElement.style.cursor = "grab";
        return;
      }
      computeNdc(ev);
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObjects([...interactiveGraspMeshes, ...interactiveObjectMeshes], false);
      const hitKind = hits[0]?.object?.userData?.kind;
      if (hitKind === "grasp") {
        const gid = String(hits[0].object.userData.graspId || "");
        renderer.domElement.style.cursor = "pointer";
        if (gid !== stateRef.current.hoveredGraspId) setHoveredGraspId(gid);
      } else if (hitKind === "object") {
        renderer.domElement.style.cursor = "pointer";
        if (stateRef.current.hoveredGraspId !== null) setHoveredGraspId(null);
      } else {
        renderer.domElement.style.cursor = "grab";
        if (stateRef.current.hoveredGraspId !== null) setHoveredGraspId(null);
      }
    };

    const onPointerUp = (ev: PointerEvent) => {
      if (!downPt || ev.button !== 0) return;
      const dist = Math.hypot(ev.clientX - downPt.x, ev.clientY - downPt.y);
      downPt = null;
      if (dist > 5) return;
      const rect = computeNdc(ev);
      raycaster.setFromCamera(pointerNdc, camera);
      const graspHits = interactiveGraspMeshes.length > 0 ? raycaster.intersectObjects(interactiveGraspMeshes, false) : [];
      if (graspHits.length > 0) {
        const gid = String(graspHits[0].object.userData.graspId || "");
        if (gid) {
          setClickedPopover(null);
          callbacksRef.current.onSelectGraspCandidate?.(gid);
          return;
        }
      }
      const objHits = interactiveObjectMeshes.length > 0 ? raycaster.intersectObjects(interactiveObjectMeshes, false) : [];
      if (objHits.length > 0) {
        const ud = objHits[0].object.userData;
        const px = Math.max(16, Math.min(rect.width - 210, ev.clientX - rect.left));
        const py = Math.max(44, Math.min(rect.height - 110, ev.clientY - rect.top));
        setClickedPopover({
          objId: Number(ud.objId),
          label: String(ud.label || "object"),
          x: px,
          y: py,
        });
        return;
      }
      setClickedPopover(null);
    };

    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    renderer.domElement.addEventListener("pointermove", onPointerMove);
    renderer.domElement.addEventListener("pointerup", onPointerUp);

    const fetchPointCloud = () => {
      if (disposed || !pointCloudClient || pcFetchInFlight || !stateRef.current.layers.pointcloud) return;
      pcFetchInFlight = true;
      lastPointCloudFetchMs = performance.now();
      const source = viewRef.current;
      const archive = archiveRef.current;
      const request = source==="scan" ? Promise.resolve(archive) : pointCloudClient.getTwinPointCloud(10000);
      void request
        .then((res) => {
          if (source!==viewRef.current || archive!==archiveRef.current || disposed || !res?.ok || !res.positions_b64 || !res.colors_b64) return;
          const posBytes = decodeBase64Bytes(res.positions_b64);
          const colBytes = decodeBase64Bytes(res.colors_b64);
          const count = Math.min(
            res.count || Math.floor(posBytes.byteLength / 12),
            Math.floor(posBytes.byteLength / 12),
            Math.floor(colBytes.byteLength / 3)
          );
          if (count <= 0) {
            pcPoints.visible = false;
            setPcCount(0);
            return;
          }
          const posArr = new Float32Array(posBytes.buffer, posBytes.byteOffset, count * 3);
          const colArr = new Uint8Array(colBytes.buffer, colBytes.byteOffset, count * 3);
          pcGeom.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
          pcGeom.setAttribute("color", new THREE.BufferAttribute(colArr, 3, true));
          pcGeom.computeBoundingSphere();
          pcPoints.visible = stateRef.current.layers.pointcloud;
          setPcCount(count);
        })
        .catch(() => undefined)
        .finally(() => {
          pcFetchInFlight = false;
        });
    };

    const scheduleFrame = () => {
      if (disposed || document.hidden || !isViewportVisible || rafId !== 0) return;
      rafId = requestAnimationFrame(animate);
    };

    const animate = (nowArg?: number) => {
      rafId = 0;
      if (disposed || document.hidden || !isViewportVisible) return;
      rafId = requestAnimationFrame(animate);
      const now = typeof nowArg === "number" ? nowArg : performance.now();
      const dt = Math.min(0.05, Math.max(0.001, (now - prevFrameMs) / 1000));
      prevFrameMs = now;

      fpsAccumFrames += 1;
      if (now - fpsLastReportMs >= 500) {
        const measuredFps = Math.round((fpsAccumFrames * 1000) / Math.max(1, now - fpsLastReportMs));
        if (fpsBadgeRef.current) {
          fpsBadgeRef.current.textContent = `${measuredFps} FPS`;
        }
        fpsAccumFrames = 0;
        fpsLastReportMs = now;
      }

      const {
        snapshot: snap,
        replay,
        replayGripper,
        palmFollow: pfProp,
        twinTeleop: ttProp,
        tcpPivot: pivProp,
        ghostJoints,
        ghostGripper,
        ikTarget,
        pivotAnchor,
        pivotConeDeg: curConeDeg,
        displayHz: curHz,
        layers: curLayers,
        visionGraspSession: vgProp,
        rehearsalPlaying: isRehPlaying,
        rehearsalSpeed: rehSpeed,
        hoveredGraspId: curHoverGid,
      } = stateRef.current;

      cadLive?.rig.showMarkers?.(curLayers);
      rightWall.visible = ["visual_grasp", "dynamics_calibration"].includes(snap?.safety?.motion_safety_scope ?? "");
      pcPoints.visible = curLayers.pointcloud && (pcGeom.getAttribute("position")?.count ?? 0) > 0;
      const archiveMode = viewRef.current==="scan";
      const archive = archiveRef.current;
      const sourceKey = viewRef.current + ":" + (archive?.timestamp ?? "");
      const pcSceneSig = archiveMode ? sourceKey : sourceKey + ":" + `${snap?.detected_objects?.length ?? 0}:${snap?.selected_grasp?.grasp_id ?? ""}`;
      if (sourceKey !== lastPcSource) {
        lastPcSource = sourceKey;
        lastPcSceneSig = "";
        pcPoints.visible = false;
        pcGeom.deleteAttribute("position");
        pcGeom.deleteAttribute("color");
        setPcCount(0);
      }
      if (
        pointCloudClient && !pcFetchInFlight &&
        curLayers.pointcloud && (!archiveMode || (archive && pcSceneSig !== lastPcSceneSig)) &&
        (now - lastPointCloudFetchMs > 1300 || pcSceneSig !== lastPcSceneSig)
      ) {
        lastPcSceneSig = pcSceneSig;
        fetchPointCloud();
      }

      const fastEntry = livePoseRef.current;
      const fast = replay === null && fastEntry.frame && now - fastEntry.rxTsMs < 400 ? fastEntry.frame : null;
      const fastPf = fast?.pf ?? null;
      const fastTt = fast?.tt ?? null;

      const pfActive = fastPf ? fastPf.active : Boolean(pfProp?.active);
      const pfVirtual = fastPf ? fastPf.virtual_preview : Boolean(pfProp?.virtual_preview);
      const pfQVirtual = fastPf ? fastPf.q_virtual_rad : pfProp?.q_virtual_rad;
      const useVirtPalm = Boolean(pfActive && pfVirtual && pfQVirtual && pfQVirtual.length === 6);

      let targetQ: number[];
      if (replay && replay.length === 6) {
        targetQ = replay;
      } else if (useVirtPalm && pfQVirtual) {
        targetQ = pfQVirtual;
      } else if (fast && fast.q?.length === 6) {
        const ageLeadS = Math.min(0.016, Math.max(0, (now - fastEntry.rxTsMs) / 1000));
        const dq = fast.dq;
        if (dq && dq.length === 6) {
          targetQ = [0, 1, 2, 3, 4, 5].map((i) => {
            const lead = Math.max(-0.025, Math.min(0.025, (dq[i] || 0) * ageLeadS));
            return (fast.q[i] || 0) + lead;
          });
        } else {
          targetQ = fast.q;
        }
      } else {
        targetQ = snap?.joint_state?.q_act_rad ?? [-0.43, 0.34, 0.37, 0.09, 0.0, 0.0];
      }

      const targetGrip = replay
        ? (replayGripper ?? snap?.joint_state?.gripper_deg ?? 240)
        : useVirtPalm
        ? (fastPf?.virtual_gripper_deg ?? pfProp?.virtual_gripper_deg ?? pfProp?.gripper_deg ?? 240)
        : (fast?.g ?? snap?.joint_state?.gripper_deg ?? 240);

      let maxJump = 0;
      for (let i = 0; i < 6; i += 1) {
        maxJump = Math.max(maxJump, Math.abs((targetQ[i] ?? 0) - smoothQ[i]));
      }
      if (!qInitialized || replay !== null || maxJump > 0.65) {
        for (let i = 0; i < 6; i += 1) smoothQ[i] = targetQ[i] ?? 0;
        smoothGrip = targetGrip;
        qInitialized = true;
      } else {
        const alphaQ = 1 - Math.exp(-44.0 * dt);
        for (let i = 0; i < 6; i += 1) {
          smoothQ[i] += ((targetQ[i] ?? 0) - smoothQ[i]) * alphaQ;
        }
        smoothGrip += (targetGrip - smoothGrip) * alphaQ;
      }

      if (cadReady && cadLive) {
        cadLive.rig.applyJoints(smoothQ, smoothGrip);
      } else {
        procLiveArm.applyJoints(smoothQ, smoothGrip);
      }

      // Ghost Arm: v15 Digital Twin target OR Twin Rehearsal Timeline OR legacy shadow_trajectory
      const effGhostQ =
        ghostJoints && ghostJoints.length === 6
          ? ghostJoints
          : fastTt?.active && fastTt.mode !== "MONITOR" && fastTt.q_des_rad?.length === 6
          ? fastTt.q_des_rad
          : null;
      const effGhostGrip = ghostGripper ?? fastTt?.gripper_des_deg ?? smoothGrip;
      const hasGhostCmd = Boolean(effGhostQ && effGhostQ.length === 6);
      const rehearsal = snap?.twin_rehearsal ?? null;
      const shadowTraj = snap?.shadow_trajectory ?? [];

      let activeCarriedPos: [number, number, number] | null = null;
      let activeCarriedSize: [number, number, number] = [0.05, 0.05, 0.065];

      if (hasGhostCmd && effGhostQ) {
        if (cadReady && cadShadow) {
          procShadowArm.root.visible = false;
          cadShadow.rig.root.visible = true;
          cadShadow.rig.applyJoints(effGhostQ, effGhostGrip);
        } else {
          procShadowArm.root.visible = true;
          procShadowArm.applyJoints(effGhostQ, effGhostGrip);
        }
      } else if (rehearsal && rehearsal.frames?.length >= 2) {
        const dur = Math.max(0.5, rehearsal.total_duration_s || rehearsal.frames[rehearsal.frames.length - 1].t_s || 4.0);
        if (isRehPlaying) {
          let nextP = rehearsalProgressRef.current + (dt * (rehSpeed || 1)) / dur;
          if (nextP > 1) nextP = nextP - Math.floor(nextP);
          rehearsalProgressRef.current = nextP;
          if (now - lastProgressEmitMs > 65) {
            lastProgressEmitMs = now;
            callbacksRef.current.onRehearsalProgressChange?.(nextP);
          }
        }
        const sample = sampleRehearsalAtTime(rehearsal.frames, rehearsalProgressRef.current * dur);
        if (cadReady && cadShadow) {
          procShadowArm.root.visible = false;
          cadShadow.rig.root.visible = true;
          cadShadow.rig.applyJoints(sample.q, sample.grip);
        } else {
          procShadowArm.root.visible = true;
          procShadowArm.applyJoints(sample.q, sample.grip);
        }
        activeCarriedSize = rehearsal.target_size_m || [0.05, 0.05, 0.065];
        if (sample.holding) {
          activeCarriedPos = sample.tcp;
        } else if (
          rehearsal.mode === "pick_and_place" &&
          rehearsal.place_pos_m &&
          (sample.stage === "open" || sample.stage === "retreat" || sample.stage === "return_observe")
        ) {
          activeCarriedPos = rehearsal.place_pos_m;
        } else {
          activeCarriedPos = rehearsal.target_pos_m;
        }
      } else if (shadowTraj.length > 0) {
        if (now - lastTick > 70) {
          shadowIdx = (shadowIdx + 1) % shadowTraj.length;
          lastTick = now;
        }
        const qSh = shadowTraj[shadowIdx] ?? smoothQ;
        if (cadReady && cadShadow) {
          procShadowArm.root.visible = false;
          cadShadow.rig.root.visible = true;
          cadShadow.rig.applyJoints(qSh, 180);
        } else {
          procShadowArm.root.visible = true;
          procShadowArm.applyJoints(qSh, 180);
        }
      } else {
        procShadowArm.root.visible = false;
        if (cadShadow) cadShadow.rig.root.visible = false;
      }

      if (!activeCarriedPos && snap?.held_object && snap.joint_state?.tcp_pos_m?.length === 3) {
        activeCarriedPos = snap.joint_state.tcp_pos_m;
      }
      if (activeCarriedPos) {
        carriedMesh.visible = true;
        carriedMesh.position.set(activeCarriedPos[0], activeCarriedPos[1], activeCarriedPos[2]);
        carriedMesh.scale.set(
          Math.max(0.025, activeCarriedSize[0]),
          Math.max(0.025, activeCarriedSize[1]),
          Math.max(0.025, activeCarriedSize[2])
        );
      } else {
        carriedMesh.visible = false;
      }

      // Native-Hz smooth palm target sphere & camera optical aim ray
      const pfVisible = fastPf ? fastPf.visible : Boolean(pfProp?.visible);
      const pfWorld = fastPf ? fastPf.palm_world_xyz : pfProp?.palm_world_xyz;
      const pfTcp = fastPf ? fastPf.tcp_xyz : pfProp?.tcp_xyz;
      const pfRayEnd = fastPf ? (fastPf.palm_world_xyz ?? fastPf.camera_ray_end_xyz) : (pfProp?.palm_world_xyz ?? pfProp?.camera_ray_end_xyz);
      const alphaMarker = 1 - Math.exp(-36.0 * dt);

      if (pfActive && pfVisible && pfWorld && pfWorld.length === 3) {
        const targetVec = robotToThree(pfWorld);
        if (!palmInitialized || !palmGroup.visible) {
          smoothPalmPos.copy(targetVec);
          palmInitialized = true;
        } else {
          smoothPalmPos.lerp(targetVec, alphaMarker);
        }
        palmGroup.visible = true;
        palmGroup.position.copy(smoothPalmPos);
      } else {
        palmGroup.visible = false;
        palmInitialized = false;
      }

      if (pfActive && pfTcp && pfRayEnd && pfTcp.length === 3 && pfRayEnd.length === 3) {
        const posAttr = aimRayGeom.getAttribute("position") as THREE.BufferAttribute;
        const p0 = robotToThree(pfTcp);
        const p1 = robotToThree(pfRayEnd);
        if (!rayInitialized || !aimRayLine.visible) {
          smoothRayStart.copy(p0);
          smoothRayEnd.copy(p1);
          rayInitialized = true;
        } else {
          smoothRayStart.lerp(p0, alphaMarker);
          smoothRayEnd.lerp(p1, alphaMarker);
        }
        posAttr.setXYZ(0, smoothRayStart.x, smoothRayStart.y, smoothRayStart.z);
        posAttr.setXYZ(1, smoothRayEnd.x, smoothRayEnd.y, smoothRayEnd.z);
        posAttr.needsUpdate = true;
        aimRayLine.visible = true;
      } else {
        aimRayLine.visible = false;
        rayInitialized = false;
      }

      // Live v15 3D IK sphere marker
      const ttActive = fastTt ? fastTt.active : Boolean(ttProp?.active);
      const ttMode = fastTt ? fastTt.mode : ttProp?.mode;
      const path = ttProp?.preview_path;
      const pathSig = path && path.length > 1
        ? `${ttActive ? 1 : 0}:${path.length}:${path[0][0].toFixed(4)},${path[0][1].toFixed(4)},${path[0][2].toFixed(4)}:${path[path.length-1][0].toFixed(4)},${path[path.length-1][1].toFixed(4)},${path[path.length-1][2].toFixed(4)}`
        : "empty";
      if (lastPathSig !== pathSig) {
        lastPathSig = pathSig;
        previewLine.visible = Boolean(ttActive && path && path.length > 1);
        if (previewLine.visible && path) {
          previewLine.geometry.dispose();
          previewLine.geometry = new THREE.BufferGeometry().setFromPoints(path.map(robotToThree));
        }
      }
      const rotate = ttMode === "TCP_PIVOT";
      const point = rotate ? (fastTt?.pivot_anchor_xyz ?? ttProp?.pivot_anchor_xyz) : (fastTt?.ik_target_xyz ?? ttProp?.ik_target_xyz);
      const opSynced = fastTt?.operator_synced ?? ttProp?.operator_synced;
      const opLive = fastTt?.operator_live ?? ttProp?.operator_live;
      const isRealBackend = snap?.backend === "real";
      const canDragReal = Boolean(livePoseClient?.twinOwner && opSynced && (!ttProp?.armed || opLive));
      const canDragSim = !isRealBackend && Boolean(livePoseClient?.sendTwinTeleopCommand);
      if (ttActive && point && (rotate || ttMode === "IK_3D") && (isRealBackend ? canDragReal : canDragSim)) {
        if (!gizmo.dragging) {
          handle.position.copy(robotToThree(point));
          anchorRot.copy(baseRot);
          const r = ttProp?.pivot_anchor_rotation;
          if (rotate && r?.length === 9) {
            _scratchMat4.set(r[0],r[1],r[2],0,r[3],r[4],r[5],0,r[6],r[7],r[8],0,0,0,0,1);
            anchorRot.multiply(_scratchQuat.setFromRotationMatrix(_scratchMat4));
          }
          const angles = rotate ? ttProp?.pivot_rpy_deg ?? [0,0,0] : [0,0,0];
          _scratchEuler.set(angles[0]*Math.PI/180,angles[1]*Math.PI/180,angles[2]*Math.PI/180,"ZYX");
          handle.quaternion.copy(anchorRot).multiply(_scratchQuat.setFromEuler(_scratchEuler));
          gizmo.setMode(rotate ? "rotate" : "translate");
          if (!gizmo.object) gizmo.attach(handle);
        }
      } else if (gizmo.object) {
        gizmo.detach();
        controls.enabled = true;
      }
      const effIk = ikTarget ?? (ttActive && ttMode === "IK_3D" ? (fastTt?.ik_target_xyz ?? ttProp?.ik_target_xyz) : null);
      if (ttActive && ttMode === "IK_3D" && effIk && effIk.length === 3) {
        const ikVec = robotToThree(effIk);
        if (!ikInitialized || !ikGroup.visible) {
          smoothIkPos.copy(ikVec);
          ikInitialized = true;
        } else {
          smoothIkPos.lerp(ikVec, alphaMarker);
        }
        ikGroup.visible = true;
        ikGroup.position.copy(smoothIkPos);
      } else {
        ikGroup.visible = false;
        ikInitialized = false;
      }

      // Live L0 200Hz TCP_PIVOT or legacy v15 TCP_PIVOT anchor & trail
      const l0Piv = pivProp ?? snap?.tcp_pivot ?? null;
      const l0Active = Boolean(l0Piv?.active);
      const l0Anchor = l0Active ? l0Piv?.telemetry?.anchor_pos_m : null;
      const l0Actual = l0Active ? l0Piv?.telemetry?.actual_pos_m : null;
      const l0ActErrMm = l0Piv?.telemetry?.actual_pos_err_norm_mm ?? 0;
      const effPivot =
        pivotAnchor ??
        (l0Anchor && l0Anchor.length === 3
          ? l0Anchor
          : ttActive && ttMode === "TCP_PIVOT"
          ? (fastTt?.pivot_anchor_xyz ?? ttProp?.pivot_anchor_xyz)
          : null);
      const effConeDeg = l0Active
        ? Math.max(l0Piv?.config?.pitch_amp_deg ?? 22, l0Piv?.config?.yaw_amp_deg ?? 22)
        : curConeDeg;
      if ((l0Active || (ttActive && ttMode === "TCP_PIVOT")) && effPivot && effPivot.length === 3) {
        const pvVec = robotToThree(effPivot);
        if (!pivotInitialized || !pivotGroup.visible) {
          smoothPivotPos.copy(pvVec);
          pivotInitialized = true;
        } else {
          smoothPivotPos.lerp(pvVec, alphaMarker);
        }
        const coneScale = Math.max(0.25, Math.min(2.0, (effConeDeg ?? 20) / 22));
        pivotCone.scale.set(1, coneScale, coneScale);
        pivotGroup.visible = true;
        pivotGroup.position.copy(smoothPivotPos);

        if (l0Active && l0Actual && l0Actual.length === 3) {
          const actVec = robotToThree(l0Actual);
          pivotActualDot.visible = true;
          pivotActualDot.position.copy(actVec);
          pivotActualMat.color.setHex(l0ActErrMm < 2.0 ? 0x10b981 : l0ActErrMm <= 5.0 ? 0xf59e0b : 0xef4444);

          pivotDriftPositions[0] = pvVec.x;
          pivotDriftPositions[1] = pvVec.y;
          pivotDriftPositions[2] = pvVec.z;
          pivotDriftPositions[3] = actVec.x;
          pivotDriftPositions[4] = actVec.y;
          pivotDriftPositions[5] = actVec.z;
          pivotDriftGeom.attributes.position.needsUpdate = true;
          pivotDriftLine.visible = true;

          const anchorKey = `${effPivot[0].toFixed(3)},${effPivot[1].toFixed(3)},${effPivot[2].toFixed(3)}`;
          if (anchorKey !== lastPivotAnchorKey) {
            lastPivotAnchorKey = anchorKey;
            pivotTrailCount = 0;
          }
          const lastIdx = pivotTrailCount > 0 ? (pivotTrailCount - 1) * 3 : -1;
          const movedEnough =
            lastIdx < 0 ||
            Math.hypot(
              actVec.x - pivotTrailPositions[lastIdx],
              actVec.y - pivotTrailPositions[lastIdx + 1],
              actVec.z - pivotTrailPositions[lastIdx + 2]
            ) > 0.0005;
          if (movedEnough) {
            if (pivotTrailCount < PIVOT_TRAIL_MAX) {
              const off = pivotTrailCount * 3;
              pivotTrailPositions[off] = actVec.x;
              pivotTrailPositions[off + 1] = actVec.y;
              pivotTrailPositions[off + 2] = actVec.z;
              pivotTrailCount += 1;
            } else {
              pivotTrailPositions.copyWithin(0, 3);
              const off = (PIVOT_TRAIL_MAX - 1) * 3;
              pivotTrailPositions[off] = actVec.x;
              pivotTrailPositions[off + 1] = actVec.y;
              pivotTrailPositions[off + 2] = actVec.z;
            }
            pivotTrailGeom.attributes.position.needsUpdate = true;
            pivotTrailGeom.setDrawRange(0, pivotTrailCount);
          }
          pivotTrailLine.visible = pivotTrailCount >= 2;
        } else {
          pivotActualDot.visible = false;
          pivotDriftLine.visible = false;
          pivotTrailLine.visible = false;
        }
      } else {
        pivotGroup.visible = false;
        pivotInitialized = false;
        pivotActualDot.visible = false;
        pivotDriftLine.visible = false;
        pivotTrailLine.visible = false;
        pivotTrailCount = 0;
        lastPivotAnchorKey = "";
      }

      // Dirty-checked world rebuild inside robotWorldGroup (Z-up robot base frame!)
      if (now - lastWorldCheckMs >= 140) {
        lastWorldCheckMs = now;
        const objs = (archiveMode ? archive?.objects : snap?.detected_objects) ?? [];
        const field = archiveMode ? archive?.obstacles : snap?.obstacles;
        const boxes = field?.boxes ?? [];
        const spheres = field?.spheres ?? [];
        const cands = archiveMode ? [] : snap?.grasp_candidates ?? [];
        const selGid = snap?.selected_grasp?.grasp_id ?? "";
        const selTgt = (vgProp?.config?.selected_target ?? "").trim().toLowerCase();
        const destTgt =
          vgProp?.config?.action_mode === "pick_and_place" ? (vgProp.config.destination ?? "").trim().toLowerCase() : "";
        const tcpPath = snap?.shadow_tcp_path ?? [];
        const pickPath = rehearsal?.tcp_path_pick ?? [];
        const placePath = rehearsal?.tcp_path_place ?? [];
        const worldKey = [viewRef.current, archive?.timestamp, JSON.stringify(boxes),
          objs.map((o) => `${o.obj_id}:${o.label}:${o.color_tag}:${o.position_base_m.map((v) => v.toFixed(3)).join(",")}`).join(";"),
          curLayers.obstacles ? spheres.map((s) => `${s.radius_m.toFixed(3)}:${s.center_m.map((v) => v.toFixed(3)).join(",")}`).join(";") : "noobs",
          curLayers.grasps ? `${cands.map((c) => `${c.grasp_id}:${c.score.toFixed(2)}`).join(",")}|sel=${selGid}|hov=${curHoverGid ?? ""}` : "nograsp",
          curLayers.path
            ? `${pickPath.length}:${placePath.length}:${tcpPath.length}:${rehearsal?.rehearsal_id ?? ""}`
            : "nopath",
          `tgt=${selTgt}|dst=${destTgt}`,
        ].join("|");

        if (worldKey !== lastWorldKey) {
          lastWorldKey = worldKey;
          while (worldGroup.children.length > 0) {
            const child = worldGroup.children[0];
            worldGroup.remove(child);
            disposeObjectSubtree(child, false);
          }
          interactiveGraspMeshes = [];
          interactiveObjectMeshes = [];
          labelAnchors = [];

          const objColors: Record<string, number> = {
            blue: 0x3b82f6,
            red: 0xc2523e,
            green: 0x2f8f72,
            yellow: 0xd99026,
          };

          for (const obj of objs) {
            if (obj.label === "human_palm") continue;
            const isCylinder = obj.label.includes("cup") || obj.label.includes("bottle") || obj.label.includes("can");
            const sx = Math.max(0.025, obj.size_3d_m[0]);
            const sy = Math.max(0.025, obj.size_3d_m[1]);
            const sz = Math.max(0.035, obj.size_3d_m[2]);
            const geom = isCylinder
              ? new THREE.CylinderGeometry(Math.max(0.02, sx * 0.45), Math.max(0.018, sx * 0.42), sz, 28)
              : new THREE.BoxGeometry(sx, sy, sz);
            if (isCylinder) {
              // Align Cylinder height (Y) along Z in robot base frame
              geom.rotateX(Math.PI / 2);
            }
            const lowLbl = obj.label.toLowerCase();
            const isPick =
              Boolean(selTgt) &&
              (selTgt === `#${obj.obj_id}` || selTgt === String(obj.obj_id) || lowLbl === selTgt || lowLbl.includes(selTgt));
            const isPlace =
              !isPick && Boolean(destTgt) && (destTgt === `#${obj.obj_id}` || lowLbl === destTgt || lowLbl.includes(destTgt));

            const mesh = new THREE.Mesh(
              geom,
              new THREE.MeshStandardMaterial({
                color: objColors[obj.color_tag] ?? 0x64748b,
                roughness: 0.34,
                metalness: 0.08,
                emissive: isPick ? 0x10b981 : isPlace ? 0xf59e0b : 0x000000,
                emissiveIntensity: isPick || isPlace ? 0.22 : 0,
              })
            );
            mesh.castShadow = true;
            mesh.receiveShadow = true;
            mesh.position.set(obj.position_base_m[0], obj.position_base_m[1], obj.position_base_m[2]);
            mesh.userData = { kind: "object", objId: obj.obj_id, label: obj.label };
            worldGroup.add(mesh);
            if(!archiveMode) interactiveObjectMeshes.push(mesh);

            if (isPick || isPlace) {
              const rOuter = Math.max(sx, sy) * 0.72 + 0.016;
              const ringMesh = new THREE.Mesh(
                new THREE.RingGeometry(rOuter - 0.005, rOuter, 36),
                new THREE.MeshBasicMaterial({
                  color: isPick ? 0x10b981 : 0xf59e0b,
                  side: THREE.DoubleSide,
                  transparent: true,
                  opacity: 0.9,
                })
              );
              ringMesh.position.set(obj.position_base_m[0], obj.position_base_m[1], Math.max(0.004, obj.position_base_m[2] - sz * 0.48));
              worldGroup.add(ringMesh);
            }

            labelAnchors.push({
              objId: obj.obj_id,
              label: obj.label,
              conf: obj.confidence,
              role: isPick ? "pick" : isPlace ? "place" : "idle",
              basePos: obj.position_base_m,
              topOffset: sz * 0.55 + 0.025,
            });
          }

          if (archiveMode && archive) {
            for(const v of archive.views ?? []) {
              const dot=new THREE.Mesh(new THREE.SphereGeometry(.012,12,8),new THREE.MeshBasicMaterial({color:0x148eff}));
              dot.position.set(...v);worldGroup.add(dot);
            }
            if(archive.unseen?.length) {
              const grid=new THREE.InstancedMesh(new THREE.PlaneGeometry(.047,.047), new THREE.MeshBasicMaterial({color:0x888888,transparent:true,opacity:.22,side:THREE.DoubleSide}),archive.unseen.length);
              archive.unseen.forEach(([x,y,z],i)=>grid.setMatrixAt(i,new THREE.Matrix4().makeTranslation(x,y,z+.001)));
              worldGroup.add(grid);
            }
          }
          if (curLayers.obstacles) {
            for(const b of boxes) {
              const [x,y,z]=b.half_extents_m;
              const box=new THREE.Mesh(new THREE.BoxGeometry(x*2,y*2,z*2),new THREE.MeshBasicMaterial({color:0xf09438,wireframe:true,transparent:true,opacity:.7}));
              box.position.set(...b.center_m);
              worldGroup.add(box);
            }
            for (const sp of spheres) {
              const mesh = new THREE.Mesh(
                new THREE.SphereGeometry(sp.radius_m, 16, 16),
                new THREE.MeshBasicMaterial({ color: 0xcf2626, wireframe: true, transparent: true, opacity: 0.28 })
              );
              mesh.position.set(sp.center_m[0], sp.center_m[1], sp.center_m[2]);
              worldGroup.add(mesh);
            }
          }

          if (!archiveMode && curLayers.tracks) {
            const tracks = snap?.eskf_tracking?.tracks ?? snap?.tracks_6d ?? [];
            for (const tr of tracks) {
              const p = tr.position_m ?? tr.position_base_m ?? [0, 0, 0];
              const v = tr.linear_vel_m_s ?? tr.velocity_base_m_s ?? [0, 0, 0];
              const pred = tr.predicted_pos_m ?? [p[0] + v[0] * 0.25, p[1] + v[1] * 0.25, p[2] + v[2] * 0.25];
              const origin = new THREE.Vector3(p[0], p[1], p[2]);
              const dir = new THREE.Vector3(v[0], v[1], v[2]);
              const speed = dir.length();
              if (speed > 0.005) {
                const arrow = new THREE.ArrowHelper(dir.clone().normalize(), origin, Math.min(0.28, Math.max(0.05, speed * 0.45)), 0x06b6d4, 0.025, 0.015);
                worldGroup.add(arrow);
              }
              const leadSphere = new THREE.Mesh(
                new THREE.SphereGeometry(0.014, 12, 12),
                new THREE.MeshBasicMaterial({ color: 0x06b6d4, transparent: true, opacity: 0.55 })
              );
              leadSphere.position.set(pred[0], pred[1], pred[2]);
              worldGroup.add(leadSphere);
            }
          }

          if (curLayers.grasps && cands.length > 0) {
            for (const cand of cands.slice(0, 12)) {
              const isSel = cand.grasp_id === selGid || (!selGid && cand === cands[0]);
              const isHov = curHoverGid === cand.grasp_id;
              const built = buildCandidateGripperGroup(cand, isSel, isHov);
              worldGroup.add(built.group);
              interactiveGraspMeshes.push(...built.interactiveMeshes);
              if (isSel) {
                const appPts = [
                  new THREE.Vector3(cand.pregrasp_pos_m[0], cand.pregrasp_pos_m[1], cand.pregrasp_pos_m[2]),
                  new THREE.Vector3(cand.grasp_pos_m[0], cand.grasp_pos_m[1], cand.grasp_pos_m[2]),
                ];
                const appLine = new THREE.Line(
                  new THREE.BufferGeometry().setFromPoints(appPts),
                  new THREE.LineBasicMaterial({ color: 0x10b981, transparent: true, opacity: 0.9 })
                );
                worldGroup.add(appLine);
              }
            }
          }

          if (curLayers.path) {
            if (pickPath.length >= 2) {
              const ptsPick = pickPath.map((p) => new THREE.Vector3(p[0] ?? 0, p[1] ?? 0, p[2] ?? 0));
              worldGroup.add(
                new THREE.Line(
                  new THREE.BufferGeometry().setFromPoints(ptsPick),
                  new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.92 })
                )
              );
            } else if (tcpPath.length >= 2) {
              const pts = tcpPath.map((p) => new THREE.Vector3(p[0] ?? 0, p[1] ?? 0, p[2] ?? 0));
              worldGroup.add(
                new THREE.Line(
                  new THREE.BufferGeometry().setFromPoints(pts),
                  new THREE.LineBasicMaterial({ color: paletteCfg.shadow, transparent: true, opacity: 0.85 })
                )
              );
            }
            if (placePath.length >= 2) {
              const ptsPlace = placePath.map((p) => new THREE.Vector3(p[0] ?? 0, p[1] ?? 0, p[2] ?? 0));
              worldGroup.add(
                new THREE.Line(
                  new THREE.BufferGeometry().setFromPoints(ptsPlace),
                  new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.92 })
                )
              );
            }
            if (rehearsal?.place_pos_m) {
              const [rx, ry, rz] = rehearsal.place_pos_m;
              const reticle = new THREE.Mesh(
                new THREE.RingGeometry(0.026, 0.034, 32),
                new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide, transparent: true, opacity: 0.9 })
              );
              reticle.position.set(rx, ry, Math.max(0.004, rz - 0.01));
              worldGroup.add(reticle);
            }
          }
        }
      }

      controls.dampingFactor = Math.max(0.02, Math.min(0.14, 0.08 * (60 / Math.max(60, curHz || 60))));
      controls.update();
      renderer.render(scene, camera);

      // Update projected 2D object pills at ~16 Hz without triggering React re-renders
      if (labelsContainerRef.current && now - lastLabelSyncMs >= 60) {
        lastLabelSyncMs = now;
        const wrap = labelsContainerRef.current;
        if (!curLayers.labels || labelAnchors.length === 0) {
          if (wrap.childElementCount > 0) wrap.innerHTML = "";
        } else {
          const w = el.clientWidth;
          const h = el.clientHeight;
          const proj = new THREE.Vector3();
          const htmlParts: string[] = [];
          for (const a of labelAnchors) {
            proj.set(a.basePos[0], a.basePos[2] + a.topOffset, -a.basePos[1]);
            proj.project(camera);
            if (proj.z > 1 || proj.z < -1) continue;
            const sx = (proj.x * 0.5 + 0.5) * w;
            const sy = (-proj.y * 0.5 + 0.5) * h;
            if (sx < 12 || sx > w - 12 || sy < 24 || sy > h - 12) continue;
            const roleBadge = a.role === "pick" ? " · 抓" : a.role === "place" ? " · 放" : "";
            const roleCls = a.role === "pick" ? " is-pick" : a.role === "place" ? " is-place" : "";
            htmlParts.push(
              `<div class="rb-twin-obj-label${roleCls}" style="transform:translate(${sx.toFixed(1)}px,${sy.toFixed(1)}px) translate(-50%,-100%)">#${a.objId} ${_escHtml(String(a.label ?? ""))} ${(a.conf * 100).toFixed(0)}%${roleBadge}</div>`
            );
          }
          wrap.innerHTML = htmlParts.join("");
        }
      }
    };
    scheduleFrame();

    const onVisibilityChange = () => {
      if (document.hidden) {
        if (rafId !== 0) {
          cancelAnimationFrame(rafId);
          rafId = 0;
        }
      } else {
        scheduleFrame();
      }
    };
    document.addEventListener("visibilitychange", onVisibilityChange);

    const interObs =
      typeof IntersectionObserver !== "undefined"
        ? new IntersectionObserver(
            (entries) => {
              const vis = entries.some((entry) => entry.isIntersecting);
              isViewportVisible = vis;
              if (vis) {
                scheduleFrame();
              } else if (rafId !== 0) {
                cancelAnimationFrame(rafId);
                rafId = 0;
              }
            },
            { threshold: 0.02 }
          )
        : null;
    interObs?.observe(el);

    const onResize = () => {
      if (!el) return;
      const w = el.clientWidth;
      const h = Math.max(1, el.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);
    const resizeObs = typeof ResizeObserver !== "undefined" ? new ResizeObserver(onResize) : null;
    resizeObs?.observe(el);

    return () => {
      disposed = true;
      if (rafId !== 0) cancelAnimationFrame(rafId);
      cadLive?.cancel();
      cadShadow?.cancel();
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("pointermove", onPointerMove);
      renderer.domElement.removeEventListener("pointerup", onPointerUp);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      interObs?.disconnect();
      window.removeEventListener("resize", onResize);
      resizeObs?.disconnect();
      gizmo.detach();
      scene.remove(gizmo.getHelper());
      gizmo.dispose();
      disposeObjectSubtree(scene, true);
      controls.dispose();
      renderer.dispose();
    };
  }, [themePreset, useCadStl, cadManifest, apiBaseUrl, pointCloudClient, livePoseClient]);

  const stlBadge =
    useCadStl && cadManifest?.ok
      ? cadProgress.total > 0 && cadProgress.loaded < cadProgress.total
        ? `CAD STL (${cadProgress.loaded}/${cadProgress.total})`
        : `CAD STL (${cadManifest.mesh_count} 零件)`
      : "轻量连杆";

  const showCam = Boolean(cameraPipUrl);
  const resolvedCamTitle =
    cameraPipTitle || (palmFollow?.active ? "腕部相机 · MediaPipe" : "腕部相机 · YOLOE 识别");
  const effectiveHeight = typeof height === "number" ? `${height}px` : height;
  const rehearsal = snapshot?.twin_rehearsal ?? null;
  const layerChips: Array<{ key: keyof TwinLayerVisibility; label: string; badge?: string }> = [
    { key: "pointcloud", label: "点云", badge: pcCount > 0 ? `${(pcCount / 1000).toFixed(1)}k` : undefined },
    {
      key: "grasps",
      label: "抓姿簇",
      badge: (snapshot?.grasp_candidates?.length ?? 0) > 0 ? `${snapshot?.grasp_candidates?.length}` : undefined,
    },
    { key: "path", label: "轨迹" },
    { key: "obstacles", label: "障碍物" },
    { key: "tracks", label: "6D 追踪" },
    { key: "labels", label: "标签" },
  ];
  if (useCadStl && cadManifest?.wrist_com_m) {
    layerChips.push({key:"opticalAxis", label:"光轴"}, {key:"opticalFrame", label:"光学坐标系"}, {key:"wristCom", label:"腕部质心"});
  }

  return (
    <div className="rb-twin-shell">
      <div className="rb-twin-hud">
        <div className="rb-twin-legend">
          <span>● 实线臂: B601-RS · {stlBadge}</span>
          <span ref={fpsBadgeRef} className="rb-twin-fps-pill rb-mono" title="实时 WebGL 3D 渲染帧率（自动同步屏幕刷新率）">
            {Math.round(displayHz || 60)} FPS
          </span>
          {palmFollow?.active ? (
            <span className="rb-text-ok">
              ● v14 掌心追踪: {palmFollow.fsm_mode} · 误差 {(palmFollow.error_norm_m * 100).toFixed(1)} cm
              {palmFollow.virtual_preview ? " (3D孪生预演)" : ""}
            </span>
          ) : (tcpPivot?.active || snapshot?.tcp_pivot?.active) ? (
            <span className="rb-text-cyan">
              ● L0 200Hz TCP 定点 ({(tcpPivot ?? snapshot?.tcp_pivot)?.telemetry?.stage_label ?? "巡游"}): 实测漂移{" "}
              {((tcpPivot ?? snapshot?.tcp_pivot)?.telemetry?.actual_pos_err_norm_mm ?? 0).toFixed(2)} mm
            </span>
          ) : twinTeleop?.active ? (
            <span className="rb-text-cyan">
              ● v15 孪生控制 ({twinTeleop.mode}): {twinTeleop.armed ? "ARMED 真机联动" : "DISARMED 虚实预览"} · 角差{" "}
              {twinTeleop.align_err_deg.toFixed(1)}°
            </span>
          ) : rehearsal ? (
            <span className="rb-text-cyan">
              ● 孪生预演: {rehearsal.target_label}
              {rehearsal.mode === "pick_and_place" && rehearsal.destination ? ` → ${rehearsal.destination}` : ""} ·{" "}
              {rehearsal.algorithm.toUpperCase()} ({rehearsal.total_duration_s.toFixed(1)}s)
            </span>
          ) : (
            <span className="rb-text-cyan">● 蓝晶影子: DRY-RUN ({snapshot?.shadow_trajectory?.length ?? 0} 点)</span>
          )}
        </div>
        <div style={{ pointerEvents: "auto", display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
          <div className="rb-seg" role="group" aria-label="腕部相机视图">
            <button
              type="button"
              className={camViewMode === "hidden" ? "active" : ""}
              onClick={() => setCamViewMode("hidden")}
              title="隐藏相机预览"
            >
              <EyeOff size={11} />
              隐藏
            </button>
            <button
              type="button"
              className={camViewMode === "pip" ? "active" : ""}
              onClick={() => setCamViewMode("pip")}
              title="悬浮画中画查看实时视觉"
            >
              <PictureInPicture2 size={11} />
              浮窗
            </button>
            <button
              type="button"
              className={camViewMode === "split" ? "active" : ""}
              onClick={() => setCamViewMode("split")}
              title="将实时视觉画面并排放大展示"
            >
              <Columns2 size={11} />
              并排
            </button>
          </div>
          {cadManifest?.ok && (
            <button
              type="button"
              className="rb-btn"
              onClick={() => setUseCadStl((v) => !v)}
              title="切换真实 B601-RS CAD STL 网格或轻量参数连杆"
            >
              {useCadStl ? "切至轻量连杆" : "切至 CAD STL"}
            </button>
          )}
          {overlayActions}
        </div>
      </div>

      <div className={`rb-twin-stage-wrap ${showCam && camViewMode === "split" ? "is-split" : ""}`}>
        <div className="rb-twin-canvas-pane">
          <div ref={containerRef} style={{ width: "100%", height: effectiveHeight }} />
          <div ref={labelsContainerRef} className="rb-twin-labels-layer" />

          {twinTeleop?.active && (
            <div className="rb-twin-hud-bar">
              <div className="rb-twin-hud-pills" role="group" aria-label="3D 孪生操控模式">
                {(
                  [
                    { id: "IK_3D", label: "✥ 拖动位置 (XYZ)" },
                    { id: "TCP_PIVOT", label: "↻ 定点旋转 (RPY)" },
                    { id: "JOINT", label: "⊞ 关节微调" },
                  ] as const
                ).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    className={twinTeleop.mode === m.id ? "active" : ""}
                    onClick={() => onTwinModeChange?.(m.id)}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
              <div className="rb-twin-hud-tip">
                {twinTeleop.mode === "IK_3D"
                  ? "直接拖动末端红/绿/蓝坐标轴移动蓝色虚拟臂 · 右键旋转视角 · 滚轮缩放"
                  : twinTeleop.mode === "TCP_PIVOT"
                  ? "拖动彩色圆环绕末端定点旋转蓝色虚拟臂姿态"
                  : "使用右侧 6 轴滑块精确调整各关节角度"}
              </div>
            </div>
          )}

          <div className="rb-twin-layers" aria-label="3D 图层控制">
            {pointCloudClient?.getLatestScan && <>
              <select className="rb-twin-layer-chip" aria-label="场景建模" value={viewSource} onChange={event=>setViewSource(event.target.value as typeof viewSource)}>
                <option value="live">场景建模 · 实时点云</option>
                <option value="scan">场景建模 · 最近扫描</option>
                <option value="obstacles">场景建模 · 避障模型</option>
              </select>
              {viewSource==="scan" && <button className="rb-twin-layer-chip" onClick={()=>setRefreshScan(Date.now())}>{scanNote} ↻</button>}
            </>}
            {layerChips.map((chip) => {
              const active = layers[chip.key];
              return (
                <button
                  key={chip.key}
                  type="button"
                  className={`rb-twin-layer-chip ${active ? "active" : ""}`}
                  onClick={() => setLayers((prev) => ({ ...prev, [chip.key]: !prev[chip.key] }))}
                >
                  <span>{chip.label}</span>
                  {chip.badge && <span className="rb-mono rb-twin-layer-badge">{chip.badge}</span>}
                </button>
              );
            })}
          </div>

          {clickedPopover && (
            <div
              className="rb-twin-click-popover"
              style={{ left: clickedPopover.x, top: clickedPopover.y }}
              onClick={(e) => e.stopPropagation()}
            >
              <div className="rb-twin-click-popover-head">
                <span>
                  #{clickedPopover.objId} {clickedPopover.label}
                </span>
                <button type="button" onClick={() => setClickedPopover(null)}>
                  ×
                </button>
              </div>
              <div className="rb-twin-click-popover-actions">
                <button
                  type="button"
                  className="rb-mini-btn active"
                  onClick={() => {
                    onSelectTargetObject?.(`#${clickedPopover.objId}`, "pick");
                    setClickedPopover(null);
                  }}
                >
                  设为抓取目标
                </button>
                <button
                  type="button"
                  className="rb-mini-btn"
                  onClick={() => {
                    onSelectTargetObject?.(clickedPopover.label, "place");
                    setClickedPopover(null);
                  }}
                >
                  设为放置目标
                </button>
                <button
                  type="button"
                  className="rb-mini-btn"
                  onClick={() => {
                    onSelectTargetObject?.(`#${clickedPopover.objId}`, "rehearse");
                    setClickedPopover(null);
                  }}
                >
                  预演抓取此物
                </button>
              </div>
            </div>
          )}

          {showCam && camViewMode === "pip" && (
            <div className="rb-twin-cam-pip">
              <div className="rb-twin-cam-pip-head rb-mono">
                <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                  <Camera size={11} />
                  {resolvedCamTitle}
                </span>
                <div style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                  {palmFollow?.active && (
                    <span>{palmFollow?.visible ? `${palmFollow.target_depth_m.toFixed(2)}m` : "寻手中"}</span>
                  )}
                  <button
                    type="button"
                    className="rb-twin-cam-btn"
                    onClick={() => setCamViewMode("split")}
                    title="并排放大相机画面"
                  >
                    <Columns2 size={11} />
                  </button>
                  <button
                    type="button"
                    className="rb-twin-cam-btn"
                    onClick={() => setCamViewMode("hidden")}
                    title="隐藏浮窗"
                  >
                    <EyeOff size={11} />
                  </button>
                </div>
              </div>
              <img src={cameraPipUrl!} alt="wrist camera stream" className="rb-twin-cam-img" />
            </div>
          )}
        </div>

        {showCam && camViewMode === "split" && (
          <div className="rb-twin-cam-pane">
            <div className="rb-twin-cam-pane-head">
              <span className="rb-mono" style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <Camera size={12} className="rb-text-ok" />
                {resolvedCamTitle}
              </span>
              <div style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                {palmFollow?.active && (
                  <span className="rb-pill rb-mono rb-pill-ok">
                    {palmFollow.visible
                      ? `深度 ${palmFollow.target_depth_m.toFixed(2)}m · 误差 ${(palmFollow.error_norm_m * 100).toFixed(1)}cm`
                      : "等待手掌入镜"}
                  </span>
                )}
                <button
                  type="button"
                  className="rb-mini-btn"
                  onClick={() => setCamViewMode("pip")}
                  title="切回悬浮小窗"
                >
                  <PictureInPicture2 size={11} />
                  切回浮窗
                </button>
              </div>
            </div>
            <div className="rb-twin-cam-pane-body">
              <img src={cameraPipUrl!} alt="wrist camera split stream" className="rb-twin-cam-img-contain" />
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
