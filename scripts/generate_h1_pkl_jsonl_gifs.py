import argparse
import json
import os
import time
from pathlib import Path

import imageio.v2 as imageio
import joblib
import mujoco
import numpy as np
from PIL import Image

from robojudo.config.h1.ctrl.h1_motion_ctrl_cfg import H1MotionH2HCtrlCfg
from robojudo.config.h1.ctrl.h1_upper_body_jsonl_ctrl_cfg import H1UpperBodyJsonlCtrlCfg
from robojudo.config.h1.h1_cfg import h1_h2h, h1_upper_jsonl_override
from robojudo.pipeline.rl_pipeline import RlPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Generate two GIFs for H1: pkl-motion vs jsonl-upper-override.")
    parser.add_argument(
        "--pkl-motion-name",
        type=str,
        default="singles/1_video1_smpl_repaired_compact_623",
        help="Motion name under assets/motions/h1/phc, without .pkl",
    )
    parser.add_argument(
        "--jsonl-path",
        type=str,
        default="h1Motion/unitree_h1_upper_body_trajectory.jsonl",
        help="Path to upper-body jsonl",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=0.0,
        help="Run duration in seconds. <=0 means auto=min(pkl_duration, jsonl_duration).",
    )
    parser.add_argument("--width", type=int, default=640, help="GIF frame width.")
    parser.add_argument("--height", type=int, default=360, help="GIF frame height.")
    parser.add_argument("--gif-fps", type=int, default=25, help="GIF output fps.")
    parser.add_argument(
        "--capture-every-n-steps",
        type=int,
        default=2,
        help="Capture one frame every N sim steps (sim step is 50Hz by default).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="logs/gifs_h1_compare",
        help="Directory to store generated gifs.",
    )
    return parser.parse_args()


def prepare_runtime_home():
    runtime_home = (Path.cwd() / ".runtime_home").resolve()
    (runtime_home / ".config").mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = runtime_home.as_posix()
    os.environ["USERPROFILE"] = runtime_home.as_posix()
    os.environ["XDG_CONFIG_HOME"] = (runtime_home / ".config").as_posix()


def load_pkl_duration_s(motion_pkl_path: str):
    motion_data = joblib.load(motion_pkl_path)
    motion0 = next(iter(motion_data.values()))
    num_frames = int(motion0["root_trans_offset"].shape[0])
    fps = float(motion0.get("fps", 30.0))
    return num_frames / fps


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


def close_viewer_if_any(pipeline: RlPipeline):
    viewer = getattr(pipeline.env, "viewer", None)
    if viewer is not None:
        try:
            viewer.close()
        except Exception:
            pass


def build_pkl_pipeline(motion_name: str):
    cfg = h1_h2h()
    cfg.ctrl = [H1MotionH2HCtrlCfg(motion_name=motion_name, motion_ctrl_gui=False)]
    cfg.run_fullspeed = True
    cfg.do_safety_check = False
    return RlPipeline(cfg)


def enable_pkl_motion_playback(pipeline: RlPipeline):
    """Enable MotionH2H playback for scripted/offline rollouts.

    In interactive runs this is triggered by keyboard command [MOTION_FADE_IN].
    Here we have no keyboard controller, so we start playback explicitly.
    """
    ctrl_bundle = getattr(pipeline.ctrl_manager, "controllers", None)
    if ctrl_bundle is None:
        return
    motion_ctrl_cfg = getattr(ctrl_bundle, "MotionH2HCtrl", None)
    if motion_ctrl_cfg is None:
        return

    motion_ctrl = motion_ctrl_cfg.inst
    speed_target = float(getattr(motion_ctrl, "speed_target", 1.0))
    motion_ctrl.play_speed_ratio = max(speed_target, 0.0)


def build_jsonl_pipeline(jsonl_path: str):
    cfg = h1_upper_jsonl_override()
    cfg.ctrl = [
        H1UpperBodyJsonlCtrlCfg(
            motion_jsonl=jsonl_path,
            loop=False,
            use_interpolation=True,
            hold_last=True,
            playback_speed=1.0,
        )
    ]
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

    # UpperBodyJsonlCtrl uses wall time. Offline rendering runs faster than
    # real time, so align its wall-clock origin to the simulated rollout time.
    jsonl_ctrl._start_wall_time_s = time.monotonic() - sim_time_s / playback_speed


def render_rollout_to_frames(
    pipeline: RlPipeline,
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

    dt = pipeline.dt
    total_steps = max(1, int(np.floor(duration_s / dt)))
    capture_every_n_steps = max(1, capture_every_n_steps)

    frames = []
    for step in range(total_steps):
        sync_jsonl_playback_to_sim_time(pipeline, step * dt)
        pipeline.step()
        if step % capture_every_n_steps != 0:
            continue

        base_pos = pipeline.env.base_pos
        if base_pos is not None:
            cam.lookat[:] = base_pos

        renderer.update_scene(pipeline.env.data, cam)
        frames.append(renderer.render())

    renderer.close()
    return frames


def save_gif(frames, out_path: Path, fps: int):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Use full-frame GIF encoding (no optimization/sub-rectangles) to avoid
    # playback freeze in some Windows viewers.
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

    pkl_ctrl = H1MotionH2HCtrlCfg(motion_name=args.pkl_motion_name)
    jsonl_ctrl = H1UpperBodyJsonlCtrlCfg(motion_jsonl=args.jsonl_path)
    pkl_path = pkl_ctrl.motion_path
    jsonl_path = jsonl_ctrl.motion_path

    pkl_dur = load_pkl_duration_s(pkl_path)
    jsonl_dur = load_jsonl_duration_s(jsonl_path)
    duration_s = args.duration_s if args.duration_s > 0 else min(pkl_dur, jsonl_dur)

    ts = time.strftime("%y%m%d-%H%M%S")
    out_dir = Path(args.output_dir) / f"h1_cmp_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] pkl: {pkl_path} ({pkl_dur:.3f}s)")
    print(f"[INFO] jsonl: {jsonl_path} ({jsonl_dur:.3f}s)")
    print(f"[INFO] rollout duration: {duration_s:.3f}s")
    print(f"[INFO] output dir: {out_dir}")

    pkl_pipeline = None
    jsonl_pipeline = None
    try:
        pkl_pipeline = build_pkl_pipeline(args.pkl_motion_name)
        enable_pkl_motion_playback(pkl_pipeline)
        pkl_frames = render_rollout_to_frames(
            pkl_pipeline,
            duration_s=duration_s,
            width=args.width,
            height=args.height,
            capture_every_n_steps=args.capture_every_n_steps,
        )
        pkl_gif = out_dir / "h1_pkl_motion.gif"
        save_gif(pkl_frames, pkl_gif, fps=args.gif_fps)
        print(f"[DONE] pkl gif: {pkl_gif} (frames={len(pkl_frames)})")

        jsonl_pipeline = build_jsonl_pipeline(args.jsonl_path)
        jsonl_frames = render_rollout_to_frames(
            jsonl_pipeline,
            duration_s=duration_s,
            width=args.width,
            height=args.height,
            capture_every_n_steps=args.capture_every_n_steps,
        )
        jsonl_gif = out_dir / "h1_jsonl_upper_override.gif"
        save_gif(jsonl_frames, jsonl_gif, fps=args.gif_fps)
        print(f"[DONE] jsonl gif: {jsonl_gif} (frames={len(jsonl_frames)})")
    finally:
        if pkl_pipeline is not None:
            try:
                pkl_pipeline.env.shutdown()
            except Exception:
                pass
        if jsonl_pipeline is not None:
            try:
                jsonl_pipeline.env.shutdown()
            except Exception:
                pass


if __name__ == "__main__":
    main()
