import argparse
import os
import subprocess
import sys
from pathlib import Path


def _resolve_from(base: Path, p: str) -> Path:
    path = Path(p)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _run(cmd: list[str], cwd: Path):
    print("[RUN]", " ".join(str(c) for c in cmd))
    env = dict(os.environ)
    old_pp = env.get("PYTHONPATH", "")
    # Ensure AlphaPose root is importable when launching scripts/* as subprocess.
    env["PYTHONPATH"] = str(cwd) if not old_pp else (str(cwd) + os.pathsep + old_pp)
    subprocess.run(cmd, cwd=str(cwd), check=True, env=env)


def parse_args():
    repo_root = Path(__file__).resolve().parents[1]
    alpha_default = repo_root.parent / "AlphaPose"
    fromw1_default = repo_root.parent / "FRoM-W1"

    parser = argparse.ArgumentParser(
        description="One-shot pipeline: video.mp4 -> AlphaPose SMPL npy -> repaired compact npy -> FRoM-W1 style 623 npy.",
    )
    parser.add_argument("--video", required=True, help="Input video path (absolute or relative to AlphaPose root).")
    parser.add_argument(
        "--output-623",
        required=True,
        help="Output 623 npy path (absolute or relative to AlphaPose root).",
    )
    parser.add_argument("--alphapose-root", default=str(alpha_default), help="AlphaPose repository root.")
    parser.add_argument("--fromw1-root", default=str(fromw1_default), help="FRoM-W1 repository root.")
    parser.add_argument(
        "--reference-623",
        default="examples/out/0_feats_out.npy",
        help="Reference 623 npy (absolute or relative to AlphaPose root).",
    )

    parser.add_argument(
        "--cfg",
        default="configs/smpl/256x192_adam_lr1e-3-res34_smpl_24_3d_base_2x_mix.yaml",
        help="AlphaPose 3D config path, relative to AlphaPose root or absolute.",
    )
    parser.add_argument(
        "--checkpoint",
        default="pretrained_models/hybrik_res34_w3dpw.pth",
        help="AlphaPose checkpoint path, relative to AlphaPose root or absolute.",
    )
    parser.add_argument("--detector", default="yolo")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--pose-track", action="store_true")
    parser.add_argument("--person-index", type=int, default=-1)
    parser.add_argument("--no-root-x180-fix", action="store_true")

    parser.add_argument("--min-conf", type=float, default=0.55)
    parser.add_argument("--spike-z", type=float, default=4.0)
    parser.add_argument("--bridge-scale", type=float, default=1.5)
    parser.add_argument("--smooth-window", type=int, default=3)
    parser.add_argument("--frame-bad-ratio", type=float, default=0.35)

    parser.add_argument("--no-repair", action="store_true", help="Skip repair_smpl_npy.py.")
    parser.add_argument("--no-compact", action="store_true", help="Skip drop_missing_smpl_frames.py.")
    parser.add_argument("--keep-intermediate", action="store_true", help="Keep temp intermediate files.")
    return parser.parse_args()


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    alpha_root = Path(args.alphapose_root).resolve()
    fromw1_root = Path(args.fromw1_root).resolve()

    video_path = _resolve_from(alpha_root, args.video)
    out_623 = _resolve_from(alpha_root, args.output_623)
    out_623.parent.mkdir(parents=True, exist_ok=True)
    ref_623 = _resolve_from(alpha_root, args.reference_623)

    cfg = _resolve_from(alpha_root, args.cfg)
    checkpoint = _resolve_from(alpha_root, args.checkpoint)

    stem = out_623.stem.replace("_623", "")
    work_dir = out_623.parent
    raw = work_dir / f"{stem}_smpl_raw.npy"
    repaired = work_dir / f"{stem}_smpl_repaired.npy"
    compact = work_dir / f"{stem}_smpl_repaired_compact.npy"
    ref0_npz = work_dir / f"{stem}_ref0fmt.npz"

    cmd_infer = [
        sys.executable,
        "scripts/demo_3d_inference.py",
        "--cfg",
        str(cfg),
        "--checkpoint",
        str(checkpoint),
        "--video",
        str(video_path),
        "--outdir",
        str(work_dir),
        "--save_smpl",
        "--smpl_output",
        raw.name,
        "--detector",
        args.detector,
        "--gpus",
        args.gpus,
    ]
    if args.pose_track:
        cmd_infer.append("--pose_track")
    _run(cmd_infer, cwd=alpha_root)

    source_npy = raw
    if not args.no_repair:
        cmd_repair = [
            sys.executable,
            "scripts/repair_smpl_npy.py",
            "--input",
            str(source_npy),
            "--output",
            str(repaired),
            "--min-conf",
            str(args.min_conf),
            "--spike-z",
            str(args.spike_z),
            "--bridge-scale",
            str(args.bridge_scale),
            "--smooth-window",
            str(args.smooth_window),
            "--frame-bad-ratio",
            str(args.frame_bad_ratio),
        ]
        _run(cmd_repair, cwd=alpha_root)
        source_npy = repaired

    if not args.no_compact:
        cmd_compact = [
            sys.executable,
            "scripts/drop_missing_smpl_frames.py",
            "--input",
            str(source_npy),
            "--reference",
            str(raw),
            "--output",
            str(compact),
        ]
        _run(cmd_compact, cwd=alpha_root)
        source_npy = compact

    cmd_623 = [
        sys.executable,
        str((repo_root / "scripts" / "alphapose_npy_to_fromw1_623.py").resolve()),
        "--input-npy",
        str(source_npy),
        "--output-npz",
        str(ref0_npz),
        "--output-623",
        str(out_623),
        "--fromw1-root",
        str(fromw1_root),
        "--reference-623",
        str(ref_623),
        "--person-index",
        str(args.person_index),
    ]
    if args.no_root_x180_fix:
        cmd_623.append("--no-root-x180-fix")
    _run(cmd_623, cwd=repo_root)

    print("[DONE]")
    print("video:", video_path)
    print("raw:", raw)
    print("source_npy_for_623:", source_npy)
    print("ref0fmt_npz:", ref0_npz)
    print("output_623:", out_623)

    if not args.keep_intermediate:
        for p in [repaired, compact]:
            if p.exists():
                p.unlink()


if __name__ == "__main__":
    main()
