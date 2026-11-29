"""Numeric simulation and PPO settings shared by the portal and CLI."""
from math import isfinite

from ghost_racer.pose_estimation.ekf import MockEKFConfig


def field(label, default, low, high, step="any"):
    return dict(label=label, default=default, min=low, max=high, step=step)


AIRFRAME = {
    "camera_tilt_deg": field("カメラ固定角度 (°)", 0., -45, 90),
    "mass_g": field("全備質量 (g)", 26., 5, 100),
    "ixx": field("機体慣性 Ixx (kg·m²)", 8.2e-6, 1e-8, 0.001),
    "iyy": field("機体慣性 Iyy (kg·m²)", 8.6e-6, 1e-8, 0.001),
    "izz": field("機体慣性 Izz (kg·m²)", 14.4e-6, 1e-8, 0.001),
    "thrust_coefficient": field("ローター推力係数 (N/(rad/s)²)", 3e-7, 1e-9, 1e-5),
    "torque_arm": field("反トルクの腕長 (m)", 0.003, 0, 0.05),
    "drag_coefficient": field("二乗抗力係数 (kg/m)", 0.0015, 0, 0.1),
}

BETAFLIGHT = {}
for axis, label in [("roll", "ロール"), ("pitch", "ピッチ"), ("yaw", "ヨー")]:
    BETAFLIGHT.update({
        f"{axis}_rc_rate": field(label + " 中心感度 (°/s)", 300, 10, 2000, 10),
        f"{axis}_srate": field(label + " 最大レート (°/s)", 300, 10, 2000, 10),
        f"{axis}_expo": field(label + " Expo (%)", 0, 0, 100, 1),
        f"p_{axis}": field(label + " P", 8 if axis == "yaw" else 4, 0, 200, 1),
        f"i_{axis}": field(label + " I", 5, 0, 200, 1),
    })

MOCK = {"noise_distribution": dict(label="誤差の分布", default="normal",
                                    choices={"normal": "正規分布", "uniform": "一様分布（同じ標準偏差）"})}
for key, label, low, high in [
    ("position_noise_std", "位置観測 σ (m)", 0, 10),
    ("velocity_noise_std", "速度観測 σ (m/s)", 0, 10),
    ("attitude_noise_std", "姿勢観測 σ (rad)", 0, 3),
    ("gyro_noise_std", "ジャイロ観測 σ (rad/s)", 0, 10),
    ("accel_bias_std", "加速度バイアスの初期 σ (m/s²)", 0, 10),
    ("gyro_bias_std", "ジャイロバイアスの初期 σ (rad/s)", 0, 10),
    ("position_walk", "位置ドリフト (m/√s)", 0, 10),
    ("velocity_walk", "速度ドリフト ((m/s)/√s)", 0, 10),
    ("attitude_walk", "姿勢ドリフト (rad/√s)", 0, 3),
    ("accel_bias_walk", "加速度バイアス変動 ((m/s²)/√s)", 0, 10),
    ("gyro_bias_walk", "ジャイロバイアス変動 ((rad/s)/√s)", 0, 10),
    ("camera_hz", "カメラ周期周波数 (Hz)", 0.1, 1000),
    ("imu_hz", "推定出力周波数 (Hz)", 0.1, 1000),
    ("output_delay", "出力遅延 (秒)", 0, 5),
    ("detection_probability", "可視ゲートの検出確率 (0〜1)", 0, 1),
    ("correction_gain", "検出時の誤差補正率 (0〜1)", 0, 1),
    ("camera_fov_deg", "カメラ視野角 (°)", 0.1, 180),
    ("max_view_angle_deg", "ゲートの最大観測角 (°)", 0.1, 90),
    ("max_gate_distance", "最大検出距離 (m)", 0.01, 100),
    ("max_visual_age", "検出の有効時間 (秒)", 0.001, 60),
    ("max_position_std", "位置の有効標準偏差上限 (m)", 0.001, 100),
]:
    MOCK[key] = field(label, getattr(MockEKFConfig(), key), low, high)

PPO = {
    "learning_rate": field("学習率", 5e-5, 1e-9, 1),
    "n_epochs": field("更新エポック数", 10, 1, 100, 1),
    "gamma": field("割引率 γ", 0.99, 0, 1),
    "gae_lambda": field("GAE λ", 0.95, 0, 1),
    "clip_range": field("クリップ幅", 0.2, 0.0001, 1),
    "ent_coef": field("エントロピー係数", 0., 0, 10),
    "vf_coef": field("価値損失の係数", 0.5, 0, 10),
    "max_grad_norm": field("勾配ノルム上限", 0.5, 0.0001, 100),
    "log_std_init": field("探索の初期 log σ", -2.3, -10, 2),
}

SCHEMA = dict(airframe=AIRFRAME, betaflight=BETAFLIGHT, mock=MOCK, ppo=PPO)


def resolve_settings(raw):
    if not isinstance(raw, dict) or raw.keys() - SCHEMA.keys():
        raise ValueError("設定グループが不正です")
    resolved = {}
    for group, fields in SCHEMA.items():
        values = raw.get(group, {})
        if not isinstance(values, dict) or values.keys() - fields.keys():
            raise ValueError(f"{group} の設定名が不正です")
        resolved[group] = {}
        for key, spec in fields.items():
            value = values.get(key, spec["default"])
            if "choices" in spec:
                if not isinstance(value, str) or value not in spec["choices"]:
                    raise ValueError(f'{spec["label"]} の選択が不正です')
                resolved[group][key] = value
                continue
            step = spec["step"]
            if (type(value) not in (float, int) or not spec["min"] <= value <= spec["max"]
                    or not isfinite(value) or (step != "any" and value % step)):
                raise ValueError(f'{spec["label"]} は {spec["min"]}〜{spec["max"]} の範囲で指定してください')
            resolved[group][key] = int(value) if step != "any" else value
    inertia = sorted(resolved["airframe"][axis] for axis in ("ixx", "iyy", "izz"))
    if inertia[0] + inertia[1] < inertia[2]:
        raise ValueError("最大の主慣性モーメントは他の2軸の和以下にしてください")
    for axis in ("roll", "pitch", "yaw"):
        fc = resolved["betaflight"]
        if fc[f"{axis}_rc_rate"] > fc[f"{axis}_srate"]:
            raise ValueError(f"{axis} の最大レートは中心感度以上にしてください")
    return resolved
