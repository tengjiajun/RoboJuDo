from robojudo.controller.ctrl_cfgs import UpperBodyJsonlCtrlCfg


class H1UpperBodyJsonlCtrlCfg(UpperBodyJsonlCtrlCfg):
    motion_jsonl: str = "h1Motion/unitree_h1_upper_body_trajectory.jsonl"
    playback_speed: float = 1.0
    loop: bool = True
    use_interpolation: bool = True
    hold_last: bool = True
    clip_to_joint_limits: bool = True
    default_frame_dt: float = 1.0 / 30.0

    joint_name_map: dict[str, str] = {
        "torso": "torso_joint",
        "left_shoulder_pitch": "left_shoulder_pitch_joint",
        "left_shoulder_roll": "left_shoulder_roll_joint",
        "left_shoulder_yaw": "left_shoulder_yaw_joint",
        "left_elbow": "left_elbow_joint",
        "right_shoulder_pitch": "right_shoulder_pitch_joint",
        "right_shoulder_roll": "right_shoulder_roll_joint",
        "right_shoulder_yaw": "right_shoulder_yaw_joint",
        "right_elbow": "right_elbow_joint",
    }

    target_joint_names: list[str] | None = [
        "torso",
        "left_shoulder_pitch",
        "left_shoulder_roll",
        "left_shoulder_yaw",
        "left_elbow",
        "right_shoulder_pitch",
        "right_shoulder_roll",
        "right_shoulder_yaw",
        "right_elbow",
    ]
