import argparse
import csv
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np

from robojudo.config.h1.ctrl.h1_motion_ctrl_cfg import H1MotionH2HCtrlCfg
from robojudo.config.h1.ctrl.h1_upper_body_jsonl_ctrl_cfg import H1UpperBodyJsonlCtrlCfg
from robojudo.config.h1.h1_cfg import h1_h2h, h1_upper_jsonl_override
from robojudo.pipeline.rl_pipeline import RlPipeline


UPPER_JOINT_NAMES = [
    "torso_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Compare H1 action from pkl motion vs jsonl upper-body override.")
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
    parser.add_argument(
        "--output-dir",
        type=str,
        default="logs/compare_h1_motion",
        help="Directory to save comparison outputs.",
    )
    parser.add_argument(
        "--close-viewer",
        action="store_true",
        default=True,
        help="Close mujoco viewer during rollout to speed up batch comparison.",
    )
    parser.add_argument(
        "--keep-viewer",
        action="store_true",
        help="Keep viewer window open during rollout.",
    )
    return parser.parse_args()


def prepare_runtime_home():
    """
    Avoid permission issues when third_party viewers write config under user home.
    """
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
    timestamps = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if len(line) == 0:
                continue
            row = json.loads(line)
            if "video_timestamp" in row:
                timestamps.append(float(row["video_timestamp"]))
    if len(timestamps) == 0:
        return 0.0
    timestamps = sorted(timestamps)
    return timestamps[-1] - timestamps[0]


def _try_close_viewer(pipeline: RlPipeline):
    viewer = getattr(pipeline.env, "viewer", None)
    if viewer is not None:
        try:
            viewer.close()
        except Exception:
            pass


def build_pkl_pipeline(motion_name: str):
    cfg = h1_h2h()
    cfg.ctrl = [H1MotionH2HCtrlCfg(motion_name=motion_name, motion_ctrl_gui=False)]
    cfg.do_safety_check = False
    cfg.run_fullspeed = True
    return RlPipeline(cfg)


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
    cfg.do_safety_check = False
    cfg.run_fullspeed = True
    return RlPipeline(cfg)


def get_upper_joint_indices(env_joint_names: list[str]):
    return np.asarray([env_joint_names.index(name) for name in UPPER_JOINT_NAMES], dtype=np.int32)


def run_rollout(pipeline: RlPipeline, duration_s: float, close_viewer: bool):
    if close_viewer:
        _try_close_viewer(pipeline)

    env_joint_names = list(pipeline.env.joint_names)
    upper_idx = get_upper_joint_indices(env_joint_names)
    dt = pipeline.dt
    max_steps = max(1, int(np.floor(duration_s / dt)))

    pd_target_all = []
    dof_pos_all = []
    ref_upper_all = []
    done_step = None

    for step_idx in range(max_steps):
        pipeline.env.update()
        env_data = pipeline.env.get_data()
        ctrl_data = pipeline.ctrl_manager.get_ctrl_data(env_data)

        obs, extras = pipeline.policy.get_observation(env_data, ctrl_data)
        pd_target = pipeline.policy.get_pd_target(obs)
        if hasattr(pipeline, "_apply_upper_body_override"):
            pd_target = pipeline._apply_upper_body_override(pd_target, ctrl_data)

        pipeline.env.step(pd_target, extras.get("hand_pose", None))
        pipeline.post_step_callback(env_data, ctrl_data, extras, pd_target)

        pd_target_all.append(pd_target.copy())
        dof_pos_all.append(pipeline.env.dof_pos.copy())

        ref_upper = np.full((len(upper_idx),), np.nan, dtype=np.float32)
        if "MotionH2HCtrl" in ctrl_data:
            ref_dof = np.asarray(ctrl_data["MotionH2HCtrl"]["dof_pos"], dtype=np.float32)
            ref_upper = ref_dof[upper_idx]
        elif "UpperBodyJsonlCtrl" in ctrl_data:
            override = ctrl_data["UpperBodyJsonlCtrl"]
            idx = np.asarray(override["upper_dof_indices"], dtype=np.int32)
            pos = np.asarray(override["upper_dof_pos"], dtype=np.float32)
            for k, env_idx in enumerate(upper_idx):
                hit = np.where(idx == env_idx)[0]
                if len(hit) > 0:
                    ref_upper[k] = pos[hit[0]]
        ref_upper_all.append(ref_upper)

        if "[MOTION_DONE]" in ctrl_data.get("COMMANDS", []):
            done_step = step_idx
            break

    pd_target_all = np.asarray(pd_target_all, dtype=np.float32)
    dof_pos_all = np.asarray(dof_pos_all, dtype=np.float32)
    ref_upper_all = np.asarray(ref_upper_all, dtype=np.float32)
    time_s = np.arange(pd_target_all.shape[0], dtype=np.float32) * dt

    return {
        "joint_names": env_joint_names,
        "upper_idx": upper_idx,
        "time_s": time_s,
        "pd_target": pd_target_all,
        "dof_pos": dof_pos_all,
        "ref_upper": ref_upper_all,
        "dt": dt,
        "done_step": done_step,
    }


def save_run_csv(run_data: dict, out_csv: Path):
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    joint_names = run_data["joint_names"]
    upper_idx = run_data["upper_idx"]
    time_s = run_data["time_s"]
    pd_target = run_data["pd_target"]
    dof_pos = run_data["dof_pos"]
    ref_upper = run_data["ref_upper"]

    header = ["step", "time_s"]
    for name in joint_names:
        header.append(f"pd_target__{name}")
    for name in joint_names:
        header.append(f"dof_pos__{name}")
    for name in UPPER_JOINT_NAMES:
        header.append(f"ref_upper__{name}")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(len(time_s)):
            row = [i, float(time_s[i])]
            row.extend(pd_target[i].tolist())
            row.extend(dof_pos[i].tolist())
            row.extend(ref_upper[i].tolist())
            writer.writerow(row)


def compute_summary(pkl_run: dict, jsonl_run: dict):
    upper_idx_pkl = pkl_run["upper_idx"]
    upper_idx_jsonl = jsonl_run["upper_idx"]
    assert np.array_equal(upper_idx_pkl, upper_idx_jsonl), "Upper indices mismatch across runs."

    aligned = min(len(pkl_run["time_s"]), len(jsonl_run["time_s"]))
    upper_idx = upper_idx_pkl

    pkl_pd = pkl_run["pd_target"][:aligned, :][:, upper_idx]
    jsonl_pd = jsonl_run["pd_target"][:aligned, :][:, upper_idx]
    pkl_q = pkl_run["dof_pos"][:aligned, :][:, upper_idx]
    jsonl_q = jsonl_run["dof_pos"][:aligned, :][:, upper_idx]

    pd_mae = np.mean(np.abs(pkl_pd - jsonl_pd), axis=0)
    pd_rmse = np.sqrt(np.mean((pkl_pd - jsonl_pd) ** 2, axis=0))
    q_mae = np.mean(np.abs(pkl_q - jsonl_q), axis=0)
    q_rmse = np.sqrt(np.mean((pkl_q - jsonl_q) ** 2, axis=0))

    # Tracking error within each mode (against each mode's own ref upper target)
    pkl_ref = pkl_run["ref_upper"][:aligned]
    jsonl_ref = jsonl_run["ref_upper"][:aligned]
    pkl_track = np.abs(pkl_q - pkl_ref)
    jsonl_track = np.abs(jsonl_q - jsonl_ref)

    pkl_track_mae = []
    jsonl_track_mae = []
    for j in range(len(UPPER_JOINT_NAMES)):
        p_valid = ~np.isnan(pkl_track[:, j])
        j_valid = ~np.isnan(jsonl_track[:, j])
        pkl_track_mae.append(float(np.mean(pkl_track[p_valid, j])) if np.any(p_valid) else None)
        jsonl_track_mae.append(float(np.mean(jsonl_track[j_valid, j])) if np.any(j_valid) else None)

    joint_rows = []
    for j, name in enumerate(UPPER_JOINT_NAMES):
        joint_rows.append(
            {
                "joint": name,
                "pd_target_mae_rad": float(pd_mae[j]),
                "pd_target_rmse_rad": float(pd_rmse[j]),
                "dof_pos_mae_rad": float(q_mae[j]),
                "dof_pos_rmse_rad": float(q_rmse[j]),
                "pkl_tracking_mae_rad": pkl_track_mae[j],
                "jsonl_tracking_mae_rad": jsonl_track_mae[j],
            }
        )

    return {
        "aligned_steps": int(aligned),
        "duration_s_compared": float(aligned * pkl_run["dt"]),
        "upper_joints": joint_rows,
        "global": {
            "pd_target_mae_rad_mean": float(np.mean(pd_mae)),
            "pd_target_rmse_rad_mean": float(np.mean(pd_rmse)),
            "dof_pos_mae_rad_mean": float(np.mean(q_mae)),
            "dof_pos_rmse_rad_mean": float(np.mean(q_rmse)),
            "pkl_tracking_mae_rad_mean": float(np.nanmean([v for v in pkl_track_mae if v is not None])),
            "jsonl_tracking_mae_rad_mean": float(np.nanmean([v for v in jsonl_track_mae if v is not None])),
        },
    }


def main():
    args = parse_args()
    close_viewer = args.close_viewer and (not args.keep_viewer)
    prepare_runtime_home()

    # Build configs once to resolve canonical paths
    pkl_ctrl_cfg = H1MotionH2HCtrlCfg(motion_name=args.pkl_motion_name)
    jsonl_ctrl_cfg = H1UpperBodyJsonlCtrlCfg(motion_jsonl=args.jsonl_path)

    pkl_motion_path = pkl_ctrl_cfg.motion_path
    jsonl_motion_path = jsonl_ctrl_cfg.motion_path

    pkl_duration_s = load_pkl_duration_s(pkl_motion_path)
    jsonl_duration_s = load_jsonl_duration_s(jsonl_motion_path)
    auto_duration_s = min(pkl_duration_s, jsonl_duration_s) if jsonl_duration_s > 0 else pkl_duration_s
    duration_s = args.duration_s if args.duration_s > 0 else auto_duration_s

    timestamp = time.strftime("%y%m%d-%H%M%S")
    output_dir = Path(args.output_dir) / f"cmp_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] pkl motion: {pkl_motion_path} ({pkl_duration_s:.3f}s)")
    print(f"[INFO] jsonl motion: {jsonl_motion_path} ({jsonl_duration_s:.3f}s)")
    print(f"[INFO] rollout duration: {duration_s:.3f}s")
    print(f"[INFO] output: {output_dir}")

    pkl_pipeline = None
    jsonl_pipeline = None
    try:
        pkl_pipeline = build_pkl_pipeline(args.pkl_motion_name)
        pkl_run = run_rollout(pkl_pipeline, duration_s=duration_s, close_viewer=close_viewer)

        jsonl_pipeline = build_jsonl_pipeline(args.jsonl_path)
        jsonl_run = run_rollout(jsonl_pipeline, duration_s=duration_s, close_viewer=close_viewer)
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

    save_run_csv(pkl_run, output_dir / "pkl_run.csv")
    save_run_csv(jsonl_run, output_dir / "jsonl_run.csv")
    summary = compute_summary(pkl_run, jsonl_run)

    meta = {
        "pkl_motion_path": pkl_motion_path,
        "jsonl_motion_path": jsonl_motion_path,
        "pkl_duration_s": pkl_duration_s,
        "jsonl_duration_s": jsonl_duration_s,
        "rollout_duration_s": duration_s,
        "dt_pkl": pkl_run["dt"],
        "dt_jsonl": jsonl_run["dt"],
        "steps_pkl": int(len(pkl_run["time_s"])),
        "steps_jsonl": int(len(jsonl_run["time_s"])),
        "close_viewer": close_viewer,
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": summary}, f, ensure_ascii=False, indent=2)

    print("[RESULT] global metrics:")
    for k, v in summary["global"].items():
        print(f"  - {k}: {v:.6f}")
    print("[DONE] Files generated:")
    print(f"  - {output_dir / 'pkl_run.csv'}")
    print(f"  - {output_dir / 'jsonl_run.csv'}")
    print(f"  - {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
