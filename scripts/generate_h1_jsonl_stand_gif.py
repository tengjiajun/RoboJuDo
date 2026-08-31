#!/usr/bin/env python
"""Generate an H1 GIF with standing lower body and JSONL upper-body override."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import mujoco
from PIL import Image

from robojudo.config.h1.ctrl.h1_upper_body_jsonl_ctrl_cfg import H1UpperBodyJsonlCtrlCfg
from robojudo.config.h1.h1_cfg import h1_upper_jsonl_stand_override, h1_upper_jsonl_zero_cmd_override
from robojudo.pipeline.rl_pipeline import RlPipeline


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jsonl-path",
        type=str,
        default="h1Motion/video2_naoqi_upper_body_trajectory_vel2_limited.jsonl",
        help="Path to upper-body jsonl",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=0.0,
        help="Run duration in seconds. <=0 means use full jsonl duration.",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--gif-fps", type=int, default=20)
    parser.add_argument(
        "--capture-every-n-steps",
        type=int,
        default=2,
        help="Capture one frame every N sim steps.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="logs/gifs_h1_jsonl_stand",
    )
    parser.add_argument(
        "--frozen-phase",
        type=float,
        default=0.0,
        help="Fixed gait phase passed to UnitreePolicy.",
    )
    parser.add_argument(
        "--mode",
        choices=["stand", "zero-cmd"],
        default="stand",
        help="'stand' freezes gait phase; 'zero-cmd' keeps gait phase active with zero velocity command.",
    )
    parser.add_argument(
        "--gait-phase-rate",
        type=float,
        default=1.0,
        help="Phase speed multiplier for zero-cmd mode. Lower values reduce stepping frequency.",
    )
    return parser.parse_args()


def prepare_runtime_home():
    runtime_home = (Path.cwd() / ".runtime_home").resolve()
    (runtime_home / ".config").mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = runtime_home.as_posix()
    os.environ["USERPROFILE"] = runtime_home.as_posix()
    os.environ["XDG_CONFIG_HOME"] = (runtime_home / ".config").as_posix()


def load_jsonl_duration_s(jsonl_path: str):
    ts = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "video_timestamp" in row:
                ts.append(float(row["video_timestamp"]))
    if len(ts) == 0:
        return 0.0
    ts = sorted(ts)
    if len(ts) == 1:
        return 1.0 / 30.0
    diffs = np.diff(np.asarray(ts, dtype=np.float32))
    positive_diffs = diffs[diffs > 1e-6]
    frame_dt = float(np.median(positive_diffs)) if len(positive_diffs) > 0 else 1.0 / 30.0
    return ts[-1] - ts[0] + frame_dt


def build_pipeline(jsonl_path: str, frozen_phase: float, mode: str, gait_phase_rate: float):
    if mode == "zero-cmd":
        cfg = h1_upper_jsonl_zero_cmd_override()
    else:
        cfg = h1_upper_jsonl_stand_override()

    cfg.ctrl = [
        H1UpperBodyJsonlCtrlCfg(
            motion_jsonl=jsonl_path,
            loop=False,
            use_interpolation=True,
            hold_last=True,
            playback_speed=1.0,
        )
    ]
    cfg.policy.frozen_phase = float(frozen_phase)
    cfg.policy.gait_phase_rate = float(gait_phase_rate)
    cfg.run_fullspeed = True
    cfg.do_safety_check = False
    return RlPipeline(cfg)


def sync_jsonl_playback_to_sim_time(pipeline: RlPipeline, sim_time_s: float):
    ctrl_bundle = getattr(pipeline.ctrl_manager, "controllers", None)
    if ctrl_bundle is None:
        return
    jsonl_ctrl_cfg = getattr(ctrl_bundle, "UpperBodyJsonlCtrl", None)
    if jsonl_ctrl_cfg is None:
        return

    jsonl_ctrl = jsonl_ctrl_cfg.inst
    playback_speed = float(getattr(jsonl_ctrl.cfg_ctrl, "playback_speed", 1.0))
    if playback_speed <= 0.0:
        return
    jsonl_ctrl._start_wall_time_s = time.monotonic() - sim_time_s / playback_speed


def close_viewer_if_any(pipeline: RlPipeline):
    viewer = getattr(pipeline.env, "viewer", None)
    if viewer is not None:
        try:
            viewer.close()
        except Exception:
            pass


def render_rollout_to_frames(
    pipeline: RlPipeline,
    *,
    duration_s: float,
    width: int,
    height: int,
    capture_every_n_steps: int,
):
    close_viewer_if_any(pipeline)
    renderer = mujoco.Renderer(pipeline.env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth = 180.0
    cam.elevation = -15.0
    cam.distance = 2.8

    frames = []
    dt = 1.0 / float(pipeline.freq)
    total_steps = max(1, int(np.ceil(duration_s / dt)))
    capture_every = max(1, int(capture_every_n_steps))

    try:
        for step in range(total_steps):
            sync_jsonl_playback_to_sim_time(pipeline, step * dt)
            pipeline.step()
            if step % capture_every != 0 and step != total_steps - 1:
                continue

            base_pos = pipeline.env.base_pos
            if base_pos is not None:
                cam.lookat[:] = base_pos

            renderer.update_scene(pipeline.env.data, cam)
            frames.append(renderer.render())
    finally:
        renderer.close()
    return frames


def save_gif(frames, out_path: Path, fps: int):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(1, int(round(1000.0 / max(1, fps))))
    pil_frames = [Image.fromarray(np.asarray(frame, dtype=np.uint8)) for frame in frames]
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
        disposal=2,
    )


def main():
    args = parse_args()
    prepare_runtime_home()

    jsonl_path = H1UpperBodyJsonlCtrlCfg(motion_jsonl=args.jsonl_path).motion_path
    jsonl_dur = load_jsonl_duration_s(jsonl_path)
    duration_s = args.duration_s if args.duration_s > 0 else jsonl_dur

    ts = time.strftime("%y%m%d-%H%M%S")
    out_dir = Path(args.output_dir) / f"h1_stand_jsonl_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] jsonl: {jsonl_path} ({jsonl_dur:.3f}s)")
    print(f"[INFO] rollout duration: {duration_s:.3f}s")
    print(f"[INFO] mode: {args.mode}")
    print(f"[INFO] frozen phase: {args.frozen_phase:.3f}")
    print(f"[INFO] gait phase rate: {args.gait_phase_rate:.3f}")
    print(f"[INFO] output dir: {out_dir}")

    pipeline = None
    try:
        pipeline = build_pipeline(args.jsonl_path, args.frozen_phase, args.mode, args.gait_phase_rate)
        frames = render_rollout_to_frames(
            pipeline,
            duration_s=duration_s,
            width=args.width,
            height=args.height,
            capture_every_n_steps=args.capture_every_n_steps,
        )
        gif_path = out_dir / "h1_jsonl_stand_upper_override.gif"
        save_gif(frames, gif_path, fps=args.gif_fps)
        print(f"[DONE] gif: {gif_path} (frames={len(frames)})")
    finally:
        if pipeline is not None:
            try:
                pipeline.env.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    main()
