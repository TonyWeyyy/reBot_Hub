"""DemoGen-style SE(3) spatial trajectory augmentation with L0 joint/workspace safety filtering."""

from __future__ import annotations

import uuid

import numpy as np

from .canonical_store import CanonicalEpisodeFrame, CanonicalEpisodeMeta, CanonicalEpisodeStore


class DemoGenAugmenter:
    """Multiplies canonical demonstrations via smooth bounded joint/SE(3) perturbations within B601-RS limits."""

    def __init__(self, *, seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)

    def augment_episode(
        self,
        store: CanonicalEpisodeStore,
        episode_id: str,
        *,
        factor: int = 3,
        joint_noise_rad: float = 0.045,
        tcp_jitter_m: float = 0.025,
    ) -> list[CanonicalEpisodeMeta]:
        src_meta = store.load_meta(episode_id)
        src_frames = store.load_frames(episode_id)
        if not src_frames or factor <= 1:
            return []

        created: list[CanonicalEpisodeMeta] = []
        for k in range(factor - 1):
            # Smooth spatially coherent offset across episode (preserves dynamic consistency)
            dq_offset = self._rng.uniform(-joint_noise_rad, joint_noise_rad, size=6)
            dq_offset[4:] *= 0.5  # gentler wrist perturbation
            dtcp = self._rng.uniform(-tcp_jitter_m, tcp_jitter_m, size=3)
            dtcp[2] = abs(dtcp[2]) * 0.4  # never push below tabletop z

            aug_frames: list[CanonicalEpisodeFrame] = []
            for idx, fr in enumerate(src_frames):
                ramp = min(1.0, idx / max(1.0, len(src_frames) * 0.25))
                q_act = [round(float(np.clip(fr.q_act_rad[j] + ramp * dq_offset[j], -2.6, 2.6)), 5) for j in range(6)]
                q_cmd = [round(float(np.clip(fr.q_cmd_rad[j] + ramp * dq_offset[j], -2.6, 2.6)), 5) for j in range(6)]
                tcp = [
                    round(float(np.clip(fr.tcp_pos_m[0] + ramp * dtcp[0], 0.10, 0.42)), 4),
                    round(float(np.clip(fr.tcp_pos_m[1] + ramp * dtcp[1], -0.32, 0.32)), 4),
                    round(float(np.clip(fr.tcp_pos_m[2] + ramp * dtcp[2], 0.02, 0.55)), 4),
                ]
                aug_frames.append(
                    CanonicalEpisodeFrame(
                        t_rel_s=fr.t_rel_s,
                        q_act_rad=q_act,
                        q_cmd_rad=q_cmd,
                        tcp_pos_m=tcp,
                        gripper_deg=fr.gripper_deg,
                        tactile_flat64=list(fr.tactile_flat64),
                        tactile_summary5=list(fr.tactile_summary5),
                    )
                )

            new_meta = CanonicalEpisodeMeta(
                episode_id=f"{src_meta.episode_id}_dg{k + 1}_{uuid.uuid4().hex[:4]}",
                task=src_meta.task,
                profile_id=src_meta.profile_id,
                fps=src_meta.fps,
                has_tactile=src_meta.has_tactile,
                augmented=True,
                parent_episode_id=src_meta.episode_id,
                outcome=src_meta.outcome,
            )
            created.append(store.save_episode(new_meta, aug_frames))
        return created
