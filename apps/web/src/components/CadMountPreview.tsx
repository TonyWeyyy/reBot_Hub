import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import { buildUrdfCadRig, disposeObjectSubtree } from "@rebot/ui-kit";
import type { CustomCadAttachment, HardwareConflictDetail, ReBotClient } from "@rebot/protocol-sdk";

type Props = {
  client: ReBotClient;
  draft: CustomCadAttachment;
  parents: string[];
  update: (d: CustomCadAttachment) => void;
  revision: number;
  conflicts?: HardwareConflictDetail[];
};

export function CadMountPreview(props: Props) {
  const { client, draft, revision } = props;
  const host = useRef<HTMLDivElement>(null);
  const latest = useRef(props);
  latest.current = props;
  const [error, setError] = useState("");
  const [view, setView] = useState({ axes: true, ghost: false, hull: false, com: true, rotate: false, snap: false });
  const sync = useRef<(v: typeof view, focus?: boolean) => void>(() => {});
  const restoreHighlights = useRef<() => void>(() => {});

  useEffect(() => {
    const container = host.current!;
    let dead = false, clean = () => {};
    setError("");
    async function setup() {
      const manifest = await client.getUrdfMeshes();
      const base = client.baseUrl + "/api/urdf/custom_meshes/" + encodeURIComponent(draft.id) + "/";
      const [visual, collision] = await Promise.all(["visual", "collision_hull"].map(s => new STLLoader().loadAsync(base + s)));
      if (dead) { visual.dispose(); collision.dispose(); return; }
      const renderer = new THREE.WebGLRenderer({ antialias: true });
      container.appendChild(renderer.domElement);
      const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(40, 1, .001, 20);
      scene.background = new THREE.Color(0x202936);
      const controls = new OrbitControls(camera, renderer.domElement);
      const sun = new THREE.DirectionalLight(0xffffff, 2.4);
      sun.position.set(1, 2, 3);
      scene.add(sun, new THREE.HemisphereLight(0xffffff, 0xcbd5e1, 1.9));
      const { rig, cancel } = buildUrdfCadRig(manifest, client.baseUrl, {});
      rig.applyJoints([0, 0, 0, 0, 0, 0]);
      scene.add(rig.root);
      const old = rig.root.getObjectByName("attach_" + draft.id);
      if (old) old.visible = false;
      const part = new THREE.Group();
      const bodyMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, side: THREE.DoubleSide });
      const body = new THREE.Mesh(visual, bodyMat);
      const hullMat = new THREE.MeshBasicMaterial({ color: 0xfacc15, wireframe: true });
      const hull = new THREE.Mesh(collision, hullMat);
      const axes = new THREE.AxesHelper(.08);
      const com = new THREE.Mesh(new THREE.SphereGeometry(.004), new THREE.MeshBasicMaterial({ color: 0xf97316, depthTest: false }));
      com.renderOrder = 10;
      part.add(body, hull, axes, com);
      const gizmo = new TransformControls(camera, renderer.domElement);
      gizmo.setSize(.7);
      scene.add(gizmo.getHelper());

      const highlightClones: Array<{ mesh: THREE.Mesh; original: THREE.Material | THREE.Material[]; clone: THREE.Material }> = [];
      const clearHighlights = () => {
        for (const item of highlightClones) {
          item.mesh.material = item.original;
          item.clone.dispose();
        }
        highlightClones.length = 0;
      };
      restoreHighlights.current = clearHighlights;

      const click = (e: MouseEvent) => {
        if (gizmo.axis || gizmo.dragging) return;
        const r = renderer.domElement.getBoundingClientRect(), ray = new THREE.Raycaster();
        ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) * 2 / r.width - 1, 1 - (e.clientY - r.top) * 2 / r.height), camera);
        let o: THREE.Object3D | null = ray.intersectObject(rig.root, true)[0]?.object;
        while (o) {
          if (o === part || o === old) return;
          if (latest.current.parents.includes(o.name)) {
            latest.current.update({ ...latest.current.draft, parent_link: o.name });
            return;
          }
          o = o.parent;
        }
      };
      renderer.domElement.addEventListener("dblclick", click);
      gizmo.addEventListener("dragging-changed", e => { controls.enabled = !e.value; });
      gizmo.addEventListener("mouseUp", () => {
        const r = new THREE.Euler().setFromQuaternion(part.quaternion, "ZYX");
        latest.current.update({ ...latest.current.draft, mount_xyz_m: part.position.toArray(), mount_rpy_rad: [r.x, r.y, r.z] });
      });

      sync.current = (v, focus = false) => {
        if (dead) return;
        const d = latest.current.draft;
        const conflicts = latest.current.conflicts ?? [];
        const hasConflict = conflicts.some(c => c.attachment_id === d.id);
        const parent = rig.root.getObjectByName(d.parent_link);
        if (!parent) { setError("当前装配缺少选定连杆"); return; }
        if (parent !== part.parent) { parent.add(part); gizmo.attach(part); }
        if (!gizmo.dragging) {
          part.position.fromArray(d.mount_xyz_m);
          part.rotation.set(...d.mount_rpy_rad, "ZYX");
        }
        com.position.fromArray(d.com_m || [0, 0, 0]);
        axes.visible = v.axes; com.visible = v.com; hull.visible = v.hull || hasConflict;
        bodyMat.color.setHex(hasConflict ? 0xef4444 : 0x38bdf8);
        bodyMat.emissive.setHex(hasConflict ? 0x7f1d1d : 0x000000);
        hullMat.color.setHex(hasConflict ? 0xf87171 : 0xfacc15);
        bodyMat.transparent = v.ghost || v.hull;
        bodyMat.opacity = bodyMat.transparent ? .35 : 1;

        clearHighlights();
        const collidingBodies = new Set<string>();
        for (const c of conflicts) {
          if (c.attachment_id === d.id) {
            if (c.body_a !== "attach_" + d.id) collidingBodies.add(c.body_a);
            if (c.body_b !== "attach_" + d.id) collidingBodies.add(c.body_b);
          }
        }
        const tintObject = (name: string, hex: number, emissiveHex: number) => {
          const obj = rig.root.getObjectByName(name);
          if (!obj) return;
          obj.traverse(child => {
            if (child instanceof THREE.Mesh && child !== body && child !== hull && child !== com && !part.children.includes(child)) {
              const orig = child.material;
              if (orig instanceof THREE.MeshStandardMaterial) {
                const clone = orig.clone();
                clone.color.setHex(hex);
                clone.emissive.setHex(emissiveHex);
                clone.emissiveIntensity = 0.45;
                child.material = clone;
                highlightClones.push({ mesh: child, original: orig, clone });
              }
            }
          });
        };
        if (parent.name && !collidingBodies.has(parent.name)) {
          // Subtle cyan highlight on the selected parent link (direct child meshes only).
          parent.children.forEach(ch => {
            if (ch instanceof THREE.Mesh && ch.material instanceof THREE.MeshStandardMaterial) {
              const orig = ch.material;
              const clone = orig.clone();
              clone.emissive.setHex(0x0284c7);
              clone.emissiveIntensity = 0.22;
              ch.material = clone;
              highlightClones.push({ mesh: ch, original: orig, clone });
            }
          });
        }
        for (const bName of collidingBodies) {
          tintObject(bName, 0xef4444, 0xdc2626);
        }

        gizmo.setMode(v.rotate ? "rotate" : "translate");
        gizmo.setTranslationSnap(v.snap ? .001 : null);
        gizmo.setRotationSnap(v.snap ? Math.PI / 36 : null);
        if (focus) {
          controls.target.copy(new THREE.Box3().setFromObject(body).getCenter(new THREE.Vector3()));
          camera.position.copy(controls.target).add(new THREE.Vector3(.28, .19, .32));
          controls.update();
        }
      };

      const resize = new ResizeObserver(() => {
        const w = container.clientWidth;
        if (w) { renderer.setSize(w, 320); camera.aspect = w / 320; camera.updateProjectionMatrix(); }
      });
      resize.observe(container);
      sync.current(view, true);
      renderer.setAnimationLoop(() => renderer.render(scene, camera));
      clean = () => {
        clearHighlights();
        cancel(); resize.disconnect(); renderer.setAnimationLoop(null);
        renderer.domElement.removeEventListener("dblclick", click);
        gizmo.detach(); scene.remove(gizmo.getHelper()); gizmo.dispose(); controls.dispose();
        disposeObjectSubtree(scene); renderer.dispose(); renderer.domElement.remove();
      };
    }
    setup().catch(e => !dead && setError(String(e)));
    return () => { dead = true; clean(); };
  }, [client, draft.id, revision]);

  useEffect(() => sync.current(view), [draft, view, props.conflicts]);
  const hasConflict = Boolean(props.conflicts?.some(c => c.attachment_id === draft.id));

  return <div>
    <div className="rb-row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
      {(["rotate", "snap", "axes", "ghost", "hull", "com"] as const).map((k, i) => <button key={k}
        className={"rb-mini-btn " + (view[k] ? "rb-btn-primary" : "")} aria-pressed={view[k]} onClick={() => setView({ ...view, [k]: !view[k] })}>
        {[view.rotate ? "旋转" : "平移", "步进 1 mm / 5°", "坐标轴", "透明", "碰撞凸包", "质心"][i]}</button>)}
      <button className="rb-mini-btn" onClick={() => sync.current(view, true)}>聚焦</button>
      <span className="rb-pill" style={{ fontSize: 11 }}>父连杆：{draft.parent_link}</span>
      {hasConflict && <span className="rb-pill rb-pill-danger" style={{ fontSize: 11 }}>存在干涉（已标红）</span>}
    </div>
    <div ref={host} style={{ width: "100%", minHeight: error ? 0 : 320, overflow: "hidden", borderRadius: 8, marginTop: 8 }} />
    <div className="rb-muted">{error || "双击机械臂选择父连杆（柔和青色高亮），拖动手柄调整附件，松开同步数值；冲突连杆与附件自动标红。独立预览不会控制实机。"}</div>
  </div>;
}
