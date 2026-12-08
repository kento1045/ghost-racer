# シミュレーション

```mermaid
flowchart TD
subgraph gr_main[ghost-racer/main.py]
    gate_det[Gate Detection]
    pose_est[Pose Estimation]

    subgraph crsf_if[CRSF Interface]
        tx[TX]
        rx[RX]
    end

    ekf[EKF]
    ai_model[AI Model]
end
gate_det --> pose_est --> ekf
rx --> ekf
ekf --> ai_model --> tx

subgraph files[Files]
    sim_env_conf_json[configs/hairpin.json]
    circuit_json[sim_env/layouts/*.json]
end

subgraph sim_container[Sim Container]
    sim_env_conf[Sim Env Configuration]
    circuit_conf[Circuit Configuration]

    gazebo[Gazebo]
    bf_sitl[BF SITL]

    cam_frame_delay[Camera Frame Delay]
    cam_frame[Camera Frame]
    analog_sim[Analog Simulation]

    tlm_delay[Telemetry Delay]
    imu_tlm[IMU Telemetry]

    elrs_ctl_delay[ELRS Control Delay]
end
sim_env_conf_json --> sim_env_conf
circuit_json --> circuit_conf
sim_env_conf --> circuit_conf --> gazebo
gazebo <--> bf_sitl
gazebo --> cam_frame --> analog_sim --> cam_frame_delay
gazebo -->|IMU| tlm_delay --> imu_tlm

cam_frame_delay --> gate_det
imu_tlm --> rx
tx --> elrs_ctl_delay --> bf_sitl
```

Gazebo と Betaflight SITL で飛行を再現する。
映像と IMU からゲート検出・EKF 推定を行い、操縦モデルの指令を SITL に送る。

## 実行

```sh
make sim
make sim ARGS="--seconds 3"
```

依存関係とイメージを準備し、既定では固定スティックで10秒間実行する。
macOS では Docker Desktop が停止中なら起動する。
終了・中断時に実行用コンテナを解放する。

手動実行では、Docker を起動して以下を実行する。

```sh
make setup build
.venv/bin/python -m ghost_racer.main sim --seconds 10 --frame-output /tmp/gate.png
```

操縦モデルは `--actor` にエクスポート済みの `actor.pt` を指定する。
モデル未指定時や推定が無効・期限切れの場合は固定スティックを使用する。

実行結果は `runs/sim/<日時>_<ID>/` に保存する。

| ファイル | 内容 |
|---|---|
| `run.json` | 設定と終了状態 |
| `steps.jsonl` | 送信指令・推定状態・画像時刻 |
| `camera.mp4` | 受信映像 |
| `simulator.log` | シミュレーターの標準エラー |

## 周期と遅延

| 処理 | シミュレーション時間上の周期 |
|---|---|
| Gazebo 物理更新 | 500 Hz |
| 制御・操縦モデル推論 | 100 Hz |
| カメラ | 60 fps、320 × 240 RGB、水平画角 100° |
| IMU テレメトリ | 45 Hz、機体 FRD 座標、m/s²・rad/s |

遅延の初期値は映像35 ms、テレメトリ12 ms、指令4 ms。
設定の `settings.delays_ms.camera`、`telemetry`、`sticks` で指定する。
CLI の `--camera-delay-ms`、`--telemetry-delay-ms`、`--stick-delay-ms` はその実行だけ上書きする。
Web では「パラメータセットを編集」→「シミュレーション共通遅延」で変更する。

映像には輝度ノイズ、走査線の横ずれ、信号劣化を適用する。
`--noise` は0〜1（初期値0.35）、0で無効になる。`--seed` で乱数を指定する。

## コースとゲート

共通形状は [`sim_env/circuit.json`](../sim_env/circuit.json) で指定する。単位はメートル。

| キー | 内容 | 初期値 |
|---|---|---|
| `opening` | 開口の幅・高さ | `[0.6, 0.6]` |
| `outer` | 外寸の幅・高さ | `[0.8, 0.8]` |
| `thickness` | 通過方向の奥行き | `0.006` |

位置・向きは `sim_env/layouts/*.json` で指定する。
形状を省略したゲートには共通設定を適用し、描画・衝突判定・認識・教師画像で同じ寸法を使う。
外寸は開口より大きく、奥行きは正とし、下枠が床に接しないように配置する。
記録済みコースの形状は共通設定を変更しても変わらない。

ゲートの材質色は RGB (21, 122, 198)。
飛行時はカラーマスクのレール線分を地図の辺と対応付けし、3本以上の対応から EKF を補正する。
撮影時刻に戻って補正し、その後の IMU を再適用する。四隅による PnP は検出器の評価に使用する。

## 学習

ゲート検出器の学習と使用：

```sh
.venv/bin/python -m learning.gate_detector
.venv/bin/python -m ghost_racer.main sim --detector runs/gate_detector.npy
```

Gazebo の画像と既知のゲート形状・カメラ姿勢から教師データを生成する。
既定では hairpin で学習し、chicane で評価する。

操縦モデルの PPO 学習：

```sh
make train
```

学習時も遅延付きの映像・IMU、検出器、EKF を使用する。真値は採点と通過判定に使用する。
`truth_steps` は機体ランダム化の開始時点を指定する。
学習後の評価入力は評価設定の `source` で指定する。

## Web での実行と再生

`make start` で起動し、`http://127.0.0.1:8766` で「シミュレーション」を選ぶ。
制御モデルと実行秒数を指定して開始する。
終了後は録画を再生・シークし、対応する指令・推定の有効性・指令元を確認できる。
