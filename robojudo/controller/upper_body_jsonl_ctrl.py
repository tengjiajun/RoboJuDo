import json
import logging
import os
import time

import numpy as np

from robojudo.controller import Controller, ctrl_registry
from robojudo.controller.ctrl_cfgs import UpperBodyJsonlCtrlCfg
from robojudo.environment import Environment

logger = logging.getLogger(__name__)


@ctrl_registry.register
class UpperBodyJsonlCtrl(Controller):
    cfg_ctrl: UpperBodyJsonlCtrlCfg
    env: Environment

    def __init__(self, cfg_ctrl: UpperBodyJsonlCtrlCfg, env: Environment, device="cpu"):
        super().__init__(cfg_ctrl=cfg_ctrl, env=env, device=device)
        assert self.env is not None, "Env is required for UpperBodyJsonlCtrl"

        motion_path = self.cfg_ctrl.motion_path
        assert os.path.isfile(motion_path), f"Motion jsonl not found: {motion_path}"

        self.timestamps, json_joint_names, json_angles = self._load_motion_jsonl(motion_path)

        if self.cfg_ctrl.target_joint_names is None:
            selected_json_joint_names = list(json_joint_names)
        else:
            selected_json_joint_names = list(self.cfg_ctrl.target_joint_names)
            for name in selected_json_joint_names:
                if name not in json_joint_names:
                    raise ValueError(f"target_joint_names includes unknown json joint: {name}")

        selected_json_indices = [json_joint_names.index(name) for name in selected_json_joint_names]
        self.angles = json_angles[:, selected_json_indices]
        self.json_joint_names = selected_json_joint_names

        self.override_joint_names = []
        self.override_dof_indices = []
        env_joint_names = list(self.env.joint_names)
        for json_name in self.json_joint_names:
            env_joint_name = self.cfg_ctrl.joint_name_map.get(json_name, json_name)
            if env_joint_name not in env_joint_names:
                raise ValueError(f"Mapped env joint '{env_joint_name}' not found for json joint '{json_name}'")
            self.override_joint_names.append(env_joint_name)
            self.override_dof_indices.append(env_joint_names.index(env_joint_name))

        self.override_dof_indices = np.asarray(self.override_dof_indices, dtype=np.int32)
        self.lower_limits = self.env.position_limits[self.override_dof_indices, 0]
        self.upper_limits = self.env.position_limits[self.override_dof_indices, 1]

        self.duration_s = float(self.timestamps[-1]) if len(self.timestamps) > 0 else 0.0
        self.motion_name = os.path.basename(motion_path)

        logger.info(
            f"UpperBodyJsonlCtrl loaded '{self.motion_name}' with {len(self.timestamps)} frames, "
            f"duration={self.duration_s:.3f}s, joints={self.override_joint_names}"
        )
        self.reset()

    def _load_motion_jsonl(self, motion_path: str):
        timestamps = []
        angles = []
        joint_names_ref = None

        with open(motion_path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.strip()
                if len(line) == 0:
                    continue

                row = json.loads(line)
                row_joint_names = row.get("joint_names", None)
                row_angles = row.get("angles", None)
                if row_joint_names is None or row_angles is None:
                    raise ValueError(f"Invalid jsonl row at line {lineno}: missing joint_names/angles")

                if joint_names_ref is None:
                    joint_names_ref = list(row_joint_names)
                    if len(joint_names_ref) == 0:
                        raise ValueError(f"Invalid jsonl row at line {lineno}: empty joint_names")
                elif list(row_joint_names) != joint_names_ref:
                    raise ValueError(f"Inconsistent joint_names at line {lineno}")

                if len(row_angles) != len(joint_names_ref):
                    raise ValueError(f"angles length mismatch at line {lineno}")

                if "video_timestamp" in row:
                    ts = float(row["video_timestamp"])
                elif "frame_number" in row:
                    ts = float(row["frame_number"]) * self.cfg_ctrl.default_frame_dt
                else:
                    ts = len(timestamps) * self.cfg_ctrl.default_frame_dt

                timestamps.append(ts)
                angles.append(row_angles)

        if len(timestamps) == 0 or joint_names_ref is None:
            raise ValueError("No valid frames found in jsonl motion file")

        timestamps_np = np.asarray(timestamps, dtype=np.float32)
        angles_np = np.asarray(angles, dtype=np.float32)

        order = np.argsort(timestamps_np)
        timestamps_np = timestamps_np[order]
        angles_np = angles_np[order]

        timestamps_np = timestamps_np - timestamps_np[0]
        return timestamps_np, joint_names_ref, angles_np

    def _sample_angles(self, motion_time_s: float):
        if len(self.timestamps) == 1:
            return self.angles[0].copy()

        if motion_time_s <= self.timestamps[0]:
            return self.angles[0].copy()
        if motion_time_s >= self.timestamps[-1]:
            return self.angles[-1].copy()

        idx_right = int(np.searchsorted(self.timestamps, motion_time_s, side="right"))
        idx_left = max(0, idx_right - 1)
        idx_right = min(len(self.timestamps) - 1, idx_right)

        t0 = float(self.timestamps[idx_left])
        t1 = float(self.timestamps[idx_right])
        a0 = self.angles[idx_left]
        a1 = self.angles[idx_right]

        if not self.cfg_ctrl.use_interpolation or t1 <= t0:
            return a0.copy()

        alpha = (motion_time_s - t0) / (t1 - t0)
        return (1.0 - alpha) * a0 + alpha * a1

    def _get_motion_time(self):
        elapsed = (time.monotonic() - self._start_wall_time_s) * self.cfg_ctrl.playback_speed
        if self.duration_s <= 0.0:
            return 0.0, True

        if self.cfg_ctrl.loop:
            return float(elapsed % self.duration_s), False

        if elapsed >= self.duration_s:
            return self.duration_s, True

        return float(elapsed), False

    def reset(self):
        self._start_wall_time_s = time.monotonic()
        self._done_reported = False

    def get_data(self):
        motion_time_s, done = self._get_motion_time()

        if done and not self.cfg_ctrl.loop and not self.cfg_ctrl.hold_last:
            # keep last frame anyway for strict upper-body tracking
            motion_time_s = self.duration_s

        upper_dof_pos = self._sample_angles(motion_time_s)
        if self.cfg_ctrl.clip_to_joint_limits:
            upper_dof_pos = np.clip(upper_dof_pos, self.lower_limits, self.upper_limits)

        return {
            "upper_dof_indices": self.override_dof_indices.copy(),
            "upper_dof_pos": upper_dof_pos.astype(np.float32),
            "motion_time_s": motion_time_s,
            "motion_duration_s": self.duration_s,
            "motion_done": done,
            "joint_names": self.override_joint_names,
        }

    def process_triggers(self, ctrl_data):
        commands = []
        if ctrl_data.get("motion_done", False) and (not self.cfg_ctrl.loop) and (not self._done_reported):
            commands.append("[MOTION_DONE]")
            self._done_reported = True

        return ctrl_data, commands

    def post_step_callback(self, commands=None):
        if commands is None:
            commands = []

        for command in commands:
            if command in ["[MOTION_RESET]", "[SIM_REBORN]"]:
                self.reset()
