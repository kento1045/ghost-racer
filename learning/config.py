"""Shared course/settings plus independent training/evaluation JSON sections.

Legacy flat profiles remain readable; saving writes the grouped format.
Omitted time/step limits are derived from each phase's own lap count.
"""
from dataclasses import asdict, dataclass, field, fields, replace
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from ghost_racer.pose_estimation.ekf import MockEKFConfig
from sim_env.client import ROOT

DEFAULT_PROFILE = ROOT / "configs/hairpin.json"


def number(label, default, low, high=None, step="any"):
    bounds = dict(label=label, min=low, step=step)
    if high is not None:
        bounds["max"] = high
    return field(default=default, metadata=bounds)


def option(label, default):
    return field(default=default, metadata={"label": label})


@dataclass
class AirframeConfig:
    camera_tilt_deg: float = number('カメラ固定角度 (°)', 0.0, -45, 90)
    mass_g: float = number('全備質量 (g)', 26.0, 5, 100)
    ixx: float = number('機体慣性 Ixx (kg·m²)', 8.2e-06, 1e-08, 0.001)
    iyy: float = number('機体慣性 Iyy (kg·m²)', 8.6e-06, 1e-08, 0.001)
    izz: float = number('機体慣性 Izz (kg·m²)', 1.44e-05, 1e-08, 0.001)
    thrust_coefficient_nn: float = number("ローター推力係数 (nN/(rad/s)²)", 300, 1, 10000)
    torque_arm: float = number('反トルクの腕長 (m)', 0.003, 0, 0.05)
    drag_coefficient: float = number('二乗抗力係数 (kg/m)', 0.0015, 0, 0.1)

    def simulator_parameters(self):
        values = asdict(self)
        values["thrust_coefficient"] = values.pop("thrust_coefficient_nn") / 1_000_000_000
        return values

    def __post_init__(self):
        small, middle, large = sorted((self.ixx, self.iyy, self.izz))
        if small + middle < large:
            raise ValueError("最大の主慣性モーメントは他の2軸の和以下にしてください")


@dataclass
class BetaflightConfig:
    roll_rc_rate: int = number('ロール 中心感度 (°/s)', 300, 10, 2000, 10)
    roll_srate: int = number('ロール 最大レート (°/s)', 300, 10, 2000, 10)
    roll_expo: int = number('ロール Expo (%)', 0, 0, 100, 1)
    p_roll: int = number('ロール P', 4, 0, 200, 1)
    i_roll: int = number('ロール I', 5, 0, 200, 1)
    pitch_rc_rate: int = number('ピッチ 中心感度 (°/s)', 300, 10, 2000, 10)
    pitch_srate: int = number('ピッチ 最大レート (°/s)', 300, 10, 2000, 10)
    pitch_expo: int = number('ピッチ Expo (%)', 0, 0, 100, 1)
    p_pitch: int = number('ピッチ P', 4, 0, 200, 1)
    i_pitch: int = number('ピッチ I', 5, 0, 200, 1)
    yaw_rc_rate: int = number('ヨー 中心感度 (°/s)', 300, 10, 2000, 10)
    yaw_srate: int = number('ヨー 最大レート (°/s)', 300, 10, 2000, 10)
    yaw_expo: int = number('ヨー Expo (%)', 0, 0, 100, 1)
    p_yaw: int = number('ヨー P', 8, 0, 200, 1)
    i_yaw: int = number('ヨー I', 5, 0, 200, 1)

    def __post_init__(self):
        for axis in ("roll", "pitch", "yaw"):
            if getattr(self, axis + "_rc_rate") > getattr(self, axis + "_srate"):
                raise ValueError(f"{axis} の最大レートは中心感度以上にしてください")


@dataclass
class RewardConfig:
    lambda_perc: float = number("ゲート視認性の減点係数", 0.0, 0)


@dataclass
class DelayConfig:
    camera: float = number("映像受信遅延 (ms)", 35, 0.001)
    telemetry: float = number("IMU 受信遅延 (ms)", 12, 0.001)
    sticks: float = number("スティック指令遅延 (ms)", 4, 0.001)


@dataclass
class PPOConfig:
    learning_rate: float = number('学習率', 5e-05, 1e-09, 1)
    n_epochs: int = number('更新エポック数', 10, 1, 100, 1)
    gamma: float = number('割引率 γ', 0.99**0.5, 0, 1)
    gae_lambda: float = number('GAE λ', 0.95**0.5, 0, 1)
    clip_range: float = number('クリップ幅', 0.2, 0.0001, 1)
    ent_coef: float = number('エントロピー係数', 0.0, 0, 10)
    vf_coef: float = number('価値損失の係数', 0.5, 0, 10)
    max_grad_norm: float = number('勾配ノルム上限', 0.5, 0.0001, 100)
    log_std_init: float = number('探索の初期 log σ', -2.3, -10, 2)


def numeric_schema(cls):
    result = {}
    for item in fields(cls):
        result[item.name] = dict(item.metadata, default=item.default)
    return result


# Gates and camera direction are derived from the course and the camera tilt.
MOCK_FIELDS = {
    "noise_distribution": {'label': '誤差の分布', 'choices': {'normal': '正規分布', 'uniform': '一様分布（同じ標準偏差）'}},
    "position_noise_std": {'label': '位置観測 σ (m)', 'min': 0, 'max': 10, 'step': 'any'},
    "velocity_noise_std": {'label': '速度観測 σ (m/s)', 'min': 0, 'max': 10, 'step': 'any'},
    "attitude_noise_std": {'label': '姿勢観測 σ (rad)', 'min': 0, 'max': 3, 'step': 'any'},
    "gyro_noise_std": {'label': 'ジャイロ観測 σ (rad/s)', 'min': 0, 'max': 10, 'step': 'any'},
    "accel_bias_std": {'label': '加速度バイアスの初期 σ (m/s²)', 'min': 0, 'max': 10, 'step': 'any'},
    "gyro_bias_std": {'label': 'ジャイロバイアスの初期 σ (rad/s)', 'min': 0, 'max': 10, 'step': 'any'},
    "position_walk": {'label': '位置ドリフト (m/√s)', 'min': 0, 'max': 10, 'step': 'any'},
    "velocity_walk": {'label': '速度ドリフト ((m/s)/√s)', 'min': 0, 'max': 10, 'step': 'any'},
    "attitude_walk": {'label': '姿勢ドリフト (rad/√s)', 'min': 0, 'max': 3, 'step': 'any'},
    "accel_bias_walk": {'label': '加速度バイアス変動 ((m/s²)/√s)', 'min': 0, 'max': 10, 'step': 'any'},
    "gyro_bias_walk": {'label': 'ジャイロバイアス変動 ((rad/s)/√s)', 'min': 0, 'max': 10, 'step': 'any'},
    "camera_hz": {'label': 'カメラ周期周波数 (Hz)', 'min': 0.1, 'max': 1000, 'step': 'any'},
    "imu_hz": {'label': '推定出力周波数 (Hz)', 'min': 0.1, 'max': 1000, 'step': 'any'},
    "output_delay": {'label': '出力遅延 (秒)', 'min': 0, 'max': 5, 'step': 'any'},
    "detection_probability": {'label': '可視ゲートの検出確率 (0〜1)', 'min': 0, 'max': 1, 'step': 'any'},
    "correction_gain": {'label': '検出時の誤差補正率 (0〜1)', 'min': 0, 'max': 1, 'step': 'any'},
    "camera_fov_deg": {'label': 'カメラ視野角 (°)', 'min': 0.1, 'max': 180, 'step': 'any'},
    "max_view_angle_deg": {'label': 'ゲートの最大観測角 (°)', 'min': 0.1, 'max': 90, 'step': 'any'},
    "max_gate_distance": {'label': '最大検出距離 (m)', 'min': 0.01, 'max': 100, 'step': 'any'},
    "max_visual_age": {'label': '検出の有効時間 (秒)', 'min': 0.001, 'max': 60, 'step': 'any'},
    "max_position_std": {'label': '位置の有効標準偏差上限 (m)', 'min': 0.001, 'max': 100, 'step': 'any'},
    "camera_position_body": dict(label="カメラ位置 XYZ (m)", vector=3),
}
for key, spec in MOCK_FIELDS.items():
    spec["default"] = getattr(MockEKFConfig(), key)

SCHEMA = dict(delays_ms=numeric_schema(DelayConfig), airframe=numeric_schema(AirframeConfig), betaflight=numeric_schema(BetaflightConfig),
              reward=numeric_schema(RewardConfig), mock=MOCK_FIELDS, ppo=numeric_schema(PPOConfig))


@dataclass
class Parameters:
    delays_ms: DelayConfig = field(default_factory=DelayConfig)
    airframe: AirframeConfig = field(default_factory=AirframeConfig)
    betaflight: BetaflightConfig = field(default_factory=BetaflightConfig)
    mock: MockEKFConfig = field(default_factory=MockEKFConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)


def check_keys(data, allowed):
    if not isinstance(data, dict):
        raise ValueError("設定はJSONオブジェクトで指定してください")
    unknown = data.keys() - set(allowed)
    if unknown:
        raise ValueError("不明な設定項目: " + ", ".join(sorted(unknown)))


def check_value(key, value, spec):
    if "choices" in spec:
        if not isinstance(value, str) or value not in spec["choices"]:
            raise ValueError(f"{key} の選択が不正です")
    elif "vector" in spec:
        if not isinstance(value, (list, tuple)) or len(value) != spec["vector"]:
            raise ValueError(f"{key} は3要素の配列です")
        for item in value:
            if type(item) not in (float, int) or not isfinite(item):
                raise ValueError(f"{key} は有限の数値で指定してください")
    else:
        if type(value) not in (float, int) or not isfinite(value):
            raise ValueError(f"{key} は有限の数値で指定してください")
        if value < spec["min"] or ("max" in spec and value > spec["max"]):
            raise ValueError(f"{key} が設定範囲外です")
        if spec["step"] != "any":
            if value % spec["step"]:
                raise ValueError(f'{key} は {spec["step"]} 刻みで指定してください')
            return int(value)
    return value


def parse_parameters(raw):
    check_keys(raw, SCHEMA)
    groups = {}
    for group, definitions in SCHEMA.items():
        values = raw.get(group, {})
        if group == "airframe" and isinstance(values, dict) and "thrust_coefficient" in values:
            values = values.copy()
            if "thrust_coefficient_nn" in values:
                raise ValueError("ローター推力係数は一方の単位だけで指定してください")
            old = values.pop("thrust_coefficient")
            check_value("thrust_coefficient", old, {"min": 1e-9, "max": 1e-5, "step": "any"})
            scaled = old * 1_000_000_000
            values["thrust_coefficient_nn"] = int(scaled) if scaled.is_integer() else scaled
        check_keys(values, definitions)
        groups[group] = {}
        for key, value in values.items():
            groups[group][key] = check_value(key, value, definitions[key])
    return Parameters(
        delays_ms=DelayConfig(**groups["delays_ms"]),
        airframe=AirframeConfig(**groups["airframe"]),
        betaflight=BetaflightConfig(**groups["betaflight"]),
        mock=MockEKFConfig(**groups["mock"]),
        ppo=PPOConfig(**groups["ppo"]),
        reward=RewardConfig(**groups["reward"]),
    )


def parameters_dict(parameters):
    result = asdict(parameters)
    del result["mock"]["gates"]
    del result["mock"]["camera_forward_body"]
    return result


@dataclass
class RunConfig:
    course: Path = option("コース", ROOT / "sim_env/layouts/hairpin.json")
    seed: int = number("開始シード", 7, 0, 2**32 - 1, 1)
    laps: int = number("目標周回数", 1, 1, 100, 1)
    episodes: int = number("評価走行数", 1, 1, step=1)
    seconds: float | None = number("1走の時間上限 (秒)", None, 0)
    max_steps: int | None = number("1走のステップ上限", None, 1, step=1)
    replays: Path | None = option("リプレイ保存先（runs/replays/ 配下）", None)
    settings: Parameters = field(default_factory=Parameters)

    def __post_init__(self):
        if type(self.laps) is not int:
            raise ValueError("laps は整数で指定してください")
        if self.seconds is None:
            self.seconds = 30 * self.laps
        if self.max_steps is None:
            self.max_steps = 3000 * self.laps
        for item in fields(self):
            spec = item.metadata
            if "min" in spec:
                value = getattr(self, item.name)
                if spec["step"] == 1 and type(value) is not int:
                    raise ValueError(f"{item.name} は整数で指定してください")
                check_value(item.name, value, spec)
        if self.seconds <= 0:
            raise ValueError("走行時間には正の値を指定してください")


@dataclass
class EvaluationConfig(RunConfig):
    source: str = field(default="mock", metadata={
        "label": "評価入力", "choices": {"mock": "EKF モック", "truth": "真値"},
    })

    def __post_init__(self):
        super().__post_init__()
        if self.replays is None:
            self.replays = ROOT / "runs/replays"
        if self.source not in ("mock", "truth"):
            raise ValueError("評価入力には mock または truth を指定してください")


@dataclass
class TrainingConfig(EvaluationConfig):
    steps: int = number("学習ステップ数", 8192, 1, step=1)
    truth_steps: int = number("機体ランダム化開始までのステップ数", 2048, 0, step=1)
    rollout_steps: int = number("ロールアウト長", 2048, 2, step=1)
    batch_size: int = number("バッチサイズ", 64, 2, step=1)
    evaluation: EvaluationConfig | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.batch_size > self.rollout_steps:
            raise ValueError("バッチサイズはロールアウト長以下にしてください")


TRAINING_FIELDS = ("seed", "laps", "seconds", "max_steps", "steps", "truth_steps",
                   "rollout_steps", "batch_size")
EVALUATION_FIELDS = ("seed", "laps", "episodes", "seconds", "max_steps", "source", "replays")


def evaluation_config(config):
    if not isinstance(config, TrainingConfig):
        return config
    if config.evaluation is not None:
        return replace(config.evaluation, course=config.course, settings=config.settings)
    # Flat profiles and CLI callers historically share the two phases' limits.
    return EvaluationConfig(course=config.course, settings=config.settings,
                            **{key: getattr(config, key) for key in EVALUATION_FIELDS})


def run_schema():
    specs = {item.name: dict(item.metadata) for item in fields(TrainingConfig) if item.metadata}
    return dict(common={"course": specs["course"]},
                training={key: specs[key] for key in TRAINING_FIELDS},
                evaluation={key: specs[key] for key in EVALUATION_FIELDS})


def migrate_training_fields(data):
    if not isinstance(data, dict):
        return data
    # Older profiles stored the auto-generated run path. Never reuse that path.
    old_path = data.get("output")
    if old_path is not None and (not isinstance(old_path, (str, Path)) or
                                 (ROOT / old_path).resolve().parent != ROOT / "runs/models"):
        raise ValueError("モデルの保存先は runs/models/ に固定されています")
    return {k: v for k, v in data.items() if k not in ("output", "observations")}


def parse_config(data, config_type=TrainingConfig):
    data = migrate_training_fields(data)
    check_keys(data, [item.name for item in fields(config_type)] + ["training", "evaluation"])
    if "training" in data or "evaluation" in data:
        check_keys(data, ("course", "settings", "training", "evaluation"))
        training = data.get("training", {})
        evaluation = data.get("evaluation", {})
        training = migrate_training_fields(training)
        check_keys(training, TRAINING_FIELDS)
        check_keys(evaluation, EVALUATION_FIELDS)
        common = {key: data[key] for key in ("course", "settings") if key in data}
        evaluated = parse_config({**common, **evaluation}, EvaluationConfig)
        if config_type is RunConfig or config_type is EvaluationConfig:
            return evaluated
        config = parse_config({**common, **training}, config_type)
        config.evaluation = evaluated
        return config
    check_keys(data, [item.name for item in fields(config_type)])
    values = data.copy()
    values["settings"] = parse_parameters(values.get("settings", {}))
    for key in ("course", "replays"):
        if key not in values or (key != "course" and values[key] is None):
            continue
        path = values[key]
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError(f"{key} のパスが不正です")
        values[key] = ROOT / path
    return config_type(**values)


def flat_config_dict(config):
    result = asdict(config)
    result.pop("evaluation", None)
    result["settings"] = parameters_dict(config.settings)
    for key in ("course", "replays"):
        path = result.get(key)
        if path is not None:
            result[key] = str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
    return result


def config_dict(config):
    values = flat_config_dict(config)
    result = {key: values[key] for key in ("course", "settings")}
    if isinstance(config, TrainingConfig):
        result["training"] = {key: values[key] for key in TRAINING_FIELDS}
    evaluated = flat_config_dict(evaluation_config(config))
    result["evaluation"] = {key: evaluated[key] for key in EVALUATION_FIELDS if key in evaluated}
    return result


def load_config(path):
    return parse_config(json.loads(Path(path).read_text(encoding="utf-8")))


def save_config(path, config):
    content = json.dumps(config_dict(config), indent=2, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content + "\n")
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
