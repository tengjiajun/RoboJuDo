import argparse
import importlib.util
import inspect
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R


SMPL_PARENT = [
    -1,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    9,
    9,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
    20,
    21,
]


def _run(cmd: list[str], cwd: Path):
    print("[RUN]", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _ensure_py_compat():
    # chumpy / smplx compatibility on modern numpy/python.
    np.bool = np.bool_
    np.int = int
    np.float = float
    np.complex = complex
    np.object = object
    np.unicode = str
    np.str = str
    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec


def _local_to_global_rot(local24: np.ndarray) -> np.ndarray:
    out = np.zeros_like(local24, dtype=np.float32)
    for i, parent in enumerate(SMPL_PARENT):
        if parent < 0:
            out[i] = local24[i]
        else:
            out[i] = out[parent] @ local24[i]
    return out


def _build_hand_template(is_right: bool) -> np.ndarray:
    sign = -1.0 if is_right else 1.0
    finger_dirs = {
        "index": np.array([sign, 0.12, 0.05], dtype=np.float32),
        "middle": np.array([sign, 0.00, 0.07], dtype=np.float32),
        "pinky": np.array([sign, -0.18, 0.02], dtype=np.float32),
        "ring": np.array([sign, -0.10, 0.05], dtype=np.float32),
        "thumb": np.array([sign * 0.70, 0.22, -0.10], dtype=np.float32),
    }
    seg = [0.026, 0.020, 0.016]
    roots = {}
    for name, vec in finger_dirs.items():
        d = vec / (np.linalg.norm(vec) + 1e-8)
        roots[name] = d * 0.035

    order = ["index", "middle", "pinky", "ring", "thumb"]
    out = []
    for name in order:
        d = finger_dirs[name] / (np.linalg.norm(finger_dirs[name]) + 1e-8)
        p = roots[name].copy()
        for length in seg:
            p = p + d * length
            out.append(p.copy())
    return np.asarray(out, dtype=np.float32)


def _load_joints24_from_npz(npz_path: Path, retarget_root: Path) -> tuple[np.ndarray, np.ndarray]:
    _ensure_py_compat()
    smpl_parser_file = retarget_root / "body_retarget" / "smpl_parser.py"
    spec = importlib.util.spec_from_file_location("fromw1_smpl_parser", str(smpl_parser_file))
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    SMPL_Parser = module.SMPL_Parser

    data = dict(np.load(str(npz_path), allow_pickle=True))
    poses72 = np.asarray(data["poses"][:, :72], dtype=np.float32)
    trans = np.asarray(data["trans"], dtype=np.float32)
    smpl_model = retarget_root / "models" / "smpl"
    smpl = SMPL_Parser(model_path=str(smpl_model), gender="neutral")
    _, joints24 = smpl.get_joints_verts(
        torch.from_numpy(poses72).float(),
        torch.zeros((1, 10), dtype=torch.float32),
        torch.from_numpy(trans).float(),
    )
    return joints24.detach().cpu().numpy().astype(np.float32), poses72


def _make_joints52(joints24: np.ndarray, poses72: np.ndarray) -> np.ndarray:
    theta = R.from_rotvec(poses72.reshape(-1, 24, 3).reshape(-1, 3)).as_matrix()
    theta = theta.astype(np.float32).reshape(-1, 24, 3, 3)

    t = joints24.shape[0]
    joints52 = np.zeros((t, 52, 3), dtype=np.float32)
    joints52[:, :22] = joints24[:, :22]

    hand_l = _build_hand_template(is_right=False)
    hand_r = _build_hand_template(is_right=True)
    for i in range(t):
        grot = _local_to_global_rot(theta[i])
        l_wrist = joints52[i, 20]
        r_wrist = joints52[i, 21]
        joints52[i, 22:37] = l_wrist + (grot[20] @ hand_l.T).T
        joints52[i, 37:52] = r_wrist + (grot[21] @ hand_r.T).T
    return joints52


def _joints52_to_623(
    joints52: np.ndarray,
    fromw1_root: Path,
    reference_623: Path,
    feet_thre: float,
) -> np.ndarray:
    h_gpt_root = fromw1_root / "H-GPT"
    if str(h_gpt_root) not in sys.path:
        sys.path.insert(0, str(h_gpt_root))
    from hGPT.data.motionx.scripts import motion_process as mp  # noqa: WPS433

    mean = np.load(str(fromw1_root / "H-ACT" / "retarget" / "assets" / "meta" / "mean.npy")).astype(np.float32)
    std = np.load(str(fromw1_root / "H-ACT" / "retarget" / "assets" / "meta" / "std.npy")).astype(np.float32)

    mp.l_idx1, mp.l_idx2 = 5, 8
    mp.fid_r, mp.fid_l = [8, 11], [7, 10]
    mp.face_joint_indx = [2, 1, 17, 16]
    mp.n_raw_offsets = torch.from_numpy(mp.t2m_raw_offsets)
    mp.kinematic_chain = mp.t2m_body_hand_kinematic_chain

    skel = mp.Skeleton(mp.n_raw_offsets, mp.kinematic_chain, "cpu")
    if reference_623.exists():
        ref = np.load(str(reference_623))
        if ref.ndim != 3 or ref.shape[0] != 1 or ref.shape[-1] != 623:
            raise ValueError(f"reference 623 must be (1, T, 623), got {ref.shape}")
        ref_denorm = ref[0].astype(np.float32) * std + mean
        ref_j = mp.recover_from_ric(torch.from_numpy(ref_denorm).unsqueeze(0).float(), 52)
        mp.tgt_offsets = skel.get_offsets_joints(ref_j[0, 0])
    else:
        mp.tgt_offsets = skel.get_offsets_joints(torch.from_numpy(joints52[0]))

    data, _, _, _ = mp.process_file(joints52.astype(np.float32), feet_thre)
    norm = (data.astype(np.float32) - mean) / np.maximum(std, 1e-8)
    return np.expand_dims(norm.astype(np.float32), 0)


def parse_args():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="One-shot pipeline: AlphaPose compact npy -> ref0fmt npz -> FRoM-W1-style 623 npy.",
    )
    parser.add_argument("--input-npy", default="", help="AlphaPose compact npy (dict with frames/result).")
    parser.add_argument("--output-623", required=True, help="Output 623 npy path, shape (1,T,623).")
    parser.add_argument("--output-npz", default="", help="Intermediate ref0fmt npz path.")
    parser.add_argument("--fromw1-root", default=str(repo_root.parent / "FRoM-W1"), help="FRoM-W1 root path.")
    parser.add_argument("--person-index", type=int, default=-1, help="-1 means max bbox_score per frame.")
    parser.add_argument("--feet-thre", type=float, default=0.002, help="Foot contact threshold.")
    parser.add_argument(
        "--reference-npz",
        default="",
        help="Reference npz for y-anchor/gender/mocap_framerate (default FRoM-W1 0_feats_out.npz).",
    )
    parser.add_argument(
        "--reference-623",
        default=str(repo_root.parent / "AlphaPose" / "examples" / "out" / "0_feats_out.npy"),
        help="Reference 623 npy for target offsets.",
    )
    parser.add_argument(
        "--no-root-x180-fix",
        action="store_true",
        help="Disable root x180 fix in alphapose_npy_to_ref_npz stage.",
    )
    parser.add_argument("--skip-npy-to-npz", action="store_true", help="Skip stage1 and use --output-npz directly.")
    parser.add_argument("--render-gif", default="", help="Optional output gif rendered from generated 623.")
    return parser.parse_args()


def main():
    args = parse_args()
    fromw1_root = Path(args.fromw1_root).resolve()
    retarget_root = fromw1_root / "H-ACT" / "retarget"

    in_npy = Path(args.input_npy).resolve() if args.input_npy else Path("")
    out_623 = Path(args.output_623).resolve()
    out_npz = (
        Path(args.output_npz).resolve()
        if args.output_npz
        else (in_npy.with_name(in_npy.stem + "_ref0fmt.npz") if args.input_npy else Path(""))
    )
    ref_npz = (
        Path(args.reference_npz).resolve()
        if args.reference_npz
        else (retarget_root / "data" / "smplx" / "0_feats_out.npz").resolve()
    )
    ref_623 = Path(args.reference_623).resolve()

    if not args.skip_npy_to_npz:
        if not args.input_npy:
            raise ValueError("--input-npy is required unless --skip-npy-to-npz is set")
        stage1 = (retarget_root / "scripts" / "alphapose_npy_to_ref_npz.py").resolve()
        cmd = [
            sys.executable,
            str(stage1),
            "--input-npy",
            str(in_npy),
            "--output-npz",
            str(out_npz),
            "--reference-npz",
            str(ref_npz),
            "--person-index",
            str(args.person_index),
        ]
        if args.no_root_x180_fix:
            cmd.append("--no-root-x180-fix")
        _run(cmd=cmd, cwd=retarget_root)
    elif not args.output_npz:
        raise ValueError("--skip-npy-to-npz requires --output-npz")
    elif not out_npz.exists():
        raise FileNotFoundError(f"--skip-npy-to-npz set, but npz not found: {out_npz}")

    joints24, poses72 = _load_joints24_from_npz(npz_path=out_npz, retarget_root=retarget_root)
    joints52 = _make_joints52(joints24=joints24, poses72=poses72)
    feats623 = _joints52_to_623(
        joints52=joints52,
        fromw1_root=fromw1_root,
        reference_623=ref_623,
        feet_thre=float(args.feet_thre),
    )

    out_623.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_623), feats623)
    print("[DONE] 623:", out_623)
    print("[INFO] shape:", feats623.shape, "dtype:", feats623.dtype)

    if args.render_gif:
        gif_path = Path(args.render_gif).resolve()
        alpha_pose_root = fromw1_root.parent / "AlphaPose"
        render_script = alpha_pose_root / "scripts" / "feats623_to_stickman_gif.py"
        cmd = [
            sys.executable,
            str(render_script),
            "--input",
            str(out_623),
            "--output",
            str(gif_path),
            "--fromw1-root",
            str(fromw1_root),
            "--fps",
            "30",
        ]
        _run(cmd=cmd, cwd=alpha_pose_root)


if __name__ == "__main__":
    main()
