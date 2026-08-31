#!/usr/bin/env python
"""Render a Pepper pose-stream jsonl in qiBullet and save it as a GIF."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import pybullet as p


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                frames.append(json.loads(line))
    if not frames:
        raise ValueError(f"No frames found in {path}")
    return frames


def _camera_image(client_id: int, width: int, height: int) -> np.ndarray:
    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[0.0, 0.0, 0.85],
        distance=2.25,
        yaw=35.0,
        pitch=-10.0,
        roll=0.0,
        upAxisIndex=2,
    )
    proj = p.computeProjectionMatrixFOV(
        fov=45.0,
        aspect=float(width) / float(height),
        nearVal=0.01,
        farVal=10.0,
    )
    _, _, rgba, _, _ = p.getCameraImage(
        width=width,
        height=height,
        viewMatrix=view,
        projectionMatrix=proj,
        renderer=p.ER_BULLET_HARDWARE_OPENGL,
        physicsClientId=client_id,
    )
    arr = np.asarray(rgba, dtype=np.uint8).reshape((height, width, 4))
    return arr[:, :, :3]


def _step_sim(client_id: int, steps: int) -> None:
    for _ in range(max(0, steps)):
        p.stepSimulation(physicsClientId=client_id)


def render_gif(
    *,
    jsonl_path: Path,
    output_path: Path,
    llm_pepper_root: Path,
    fps: float,
    sim_hz: float,
    width: int,
    height: int,
    speed: float,
    hold_start: float,
    hold_end: float,
) -> dict[str, Any]:
    frames = _load_jsonl(jsonl_path)
    connection = _load_module(
        "pepper_connection",
        llm_pepper_root / "pepper_module" / "connection.py",
    )

    app = connection.connect_application(
        mode="sim",
        gui=False,
        spawn_ground_plane=True,
    )
    app.start()
    client_id = int(app._sim_client_id)
    pepper = app._sim_pepper

    output_path.parent.mkdir(parents=True, exist_ok=True)
    render_frames: list[np.ndarray] = []

    try:
        p.setTimeStep(1.0 / sim_hz, physicsClientId=client_id)

        first = frames[0]
        pepper.setAngles(first["joint_names"], first["angles"], speed)
        _step_sim(client_id, int(round(hold_start * sim_hz)))

        capture_dt = 1.0 / fps
        next_capture_t = 0.0
        t0 = float(frames[0].get("video_timestamp", 0.0))
        last_t = t0

        render_frames.append(_camera_image(client_id, width, height))
        next_capture_t += capture_dt

        for idx, frame in enumerate(frames):
            current_t = float(frame.get("video_timestamp", t0)) - t0
            pepper.setAngles(frame["joint_names"], frame["angles"], speed)

            if idx + 1 < len(frames):
                next_t_abs = float(frames[idx + 1].get("video_timestamp", t0))
                segment_dt = max(0.0, next_t_abs - float(frame.get("video_timestamp", t0)))
            else:
                segment_dt = hold_end

            segment_steps = max(1, int(math.ceil(segment_dt * sim_hz)))
            for step in range(segment_steps):
                p.stepSimulation(physicsClientId=client_id)
                sim_t = current_t + ((step + 1) / sim_hz)
                while sim_t + 1e-9 >= next_capture_t:
                    render_frames.append(_camera_image(client_id, width, height))
                    next_capture_t += capture_dt

            last_t = current_t + segment_dt

        imageio.mimsave(output_path, render_frames, duration=1.0 / fps)

        preview_path = output_path.with_suffix(".first.png")
        imageio.imwrite(preview_path, render_frames[0])

        return {
            "input": str(jsonl_path),
            "output": str(output_path),
            "preview": str(preview_path),
            "source_frames": len(frames),
            "render_frames": len(render_frames),
            "fps": fps,
            "duration_s": len(render_frames) / fps,
            "sim_hz": sim_hz,
            "width": width,
            "height": height,
            "last_motion_time_s": last_t,
        }
    finally:
        try:
            app._sim_manager.stopSimulation(client_id)
        except Exception:
            try:
                if p.isConnected(client_id):
                    p.disconnect(client_id)
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--llm-pepper-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "LLM-pepper",
    )
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--sim-hz", type=float, default=240.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--hold-start", type=float, default=0.35)
    parser.add_argument("--hold-end", type=float, default=0.65)
    args = parser.parse_args()

    report = render_gif(
        jsonl_path=args.jsonl.resolve(),
        output_path=args.output.resolve(),
        llm_pepper_root=args.llm_pepper_root.resolve(),
        fps=args.fps,
        sim_hz=args.sim_hz,
        width=args.width,
        height=args.height,
        speed=args.speed,
        hold_start=args.hold_start,
        hold_end=args.hold_end,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
