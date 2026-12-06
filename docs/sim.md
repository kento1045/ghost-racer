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

## 実行

プロジェクトのルートで `make sim` を実行する。macOS でローカルの Docker Desktop が停止中なら自動起動し、エンジンが利用可能になってから続行する。正常終了時も Ctrl+C で中断した場合も動画とログを閉じ、この実行のコンテナを解放する。Docker Desktop は他の作業でも使えるよう起動したままにする。依存関係とイメージを準備し、既定で固定スティックによる 10 秒の試験を行う。`runs/sim/<日時>_<ID>/` に設定と終了状態（run.json）、各 step の送信指令・推定状態・画像時刻（steps.jsonl）、受信映像（camera.mp4）、コンテナの標準エラー（simulator.log）を保存する。引数は例として `make sim ARGS="--seconds 3"` で指定できる。MP4 は受信順に 60 fps で再生し、撮影時刻は JSONL で照合する。

手動実行する場合、初回はプロジェクトのルートで `make setup build` を実行する。Docker を起動した状態で以下を実行すると、ホストが専用の Gazebo / Betaflight SITL コンテナを作成し、終了時に解放する。

```sh
.venv/bin/python -m ghost_racer.main sim --seconds 10 --frame-output /tmp/gate.png
```

モデルを省略した場合は固定スティック指令でセンサー取得を確認する。最後の JSON に step 数、受信画像数、IMU 件数、検出した開口部の総数、EKF が採用した補正回数を出力する。辺の一部だけでも補正できるため、補正回数が完全な開口部の検出数を上回る場合がある。色・輪郭による検出器は初回から使える。操縦モデルを使う場合はエクスポート済みの `actor.pt` を `--actor` に指定する。推定が無効または古い間は初期スティック値を使用し、実際にモデルが出した指令数は `commands` に記録する。

## 周期と遅延

| 処理 | シミュレーション時間上の周期 |
|---|---|
| Gazebo 物理更新 | 500 Hz |
| 制御ステップ・操縦モデル推論 | 100 Hz（5 physics tick） |
| カメラ | 60 fps、320 × 240 RGB、水平画角 100° |
| ホストへの模擬 IMU テレメトリ | 45 Hz、機体 FRD 座標、m/s²・rad/s |

Gazebo の実画像を取得し、撮影時刻・連番・長さを JSON で返す。直後のバイナリが RGB 画素である。IMU は Gazebo の機体センサーを計測間隔内で平均する。SITL への RC 入力には既存の UDP ブリッジを使う。実機の CRSF フレーム、RF の符号化・無線伝送はこの試験の対象外である。

映像 35 ms、テレメトリ 12 ms、指令 4 ms を初期値とした。すべてモデル上の仮定値で、シミュレーション時刻で適用する。`--camera-delay-ms`、`--telemetry-delay-ms`、`--stick-delay-ms` で変更できる。指令の適用は次の物理 tick、受信は次の制御境界に丸まる。1 step に複数届く場合はまとめて渡す。初期値では最後の数サンプルが未配信なので、10 秒間の受信数は 600 枚・450 件をわずかに下回る。

Gazebo のモーター受信は、物理 tick ごとに待機中の UDP パケットを読み切り、最新の指令だけを適用する。カメラ起動やホスト側の処理待ちで接続維持パケットが溜まっても、古い指令を順番に適用して余分な制御遅延を発生させない。この修正はシミュレーターの Docker イメージに含まれ、`make sim` と Web 実行時に自動で再ビルドされる。

アナログ映像の近似には輝度ノイズ、相関した走査線の横ずれ、数フレーム続く信号劣化を使う。`--noise` は 0〜1（初期値 0.35）で、0 は元画像をそのまま返す。`--seed` が乱数を決める。

## ゲート検出と学習

ゲートの材質色は **RGB (21, 122, 198)**。描画後の画素値は照明・距離・ノイズの影響を受ける。基準検出器は色相と彩度でゲートを抽出し、輪郭の内側に閉じた四角形を探す。画素上の四隅・可視性・角ごとの輪郭適合度を返す。

飛行時は同じカラーマスクから見えているレールの線分を抽出し、地図上の内周・外周の辺と対応させる。四隅が揃わなくても、見切れや遮蔽で残った辺を利用できる。画像端そのものは観測に使わず、方向・距離・重なりを確認して重複対応を除く。3本以上の線分が対応したときだけ、画像の線が表す視線平面と地図の辺のずれをEKFへ直接入力する。画素誤差は奥行きに応じた観測分散に変換する。

履歴 IMU を露光時刻まで積分した姿勢で対応付けし、EKF は撮影時刻に戻って位置・姿勢を補正してから IMU を再適用する。Gazebo の真値は操縦入力や対応付けに使わない。四隅から求めた不確かな距離や傾きを独立した位置・姿勢測定として与えることを避ける。

四隅による PnP は検出器の評価用に残す。画面外や前景レールに隠れる候補を除外し、奥行き・再投影誤差・事前姿勢との整合性を確認する。遠方や正面から見た平面では傾きが不安定なので、IMU 姿勢で位置だけを求める。正面かどうかは光軸ではなく、ゲート中心への視線と面の法線で判定する。

```sh
.venv/bin/python -m learning.gate_detector
.venv/bin/python -m ghost_racer.main sim --detector runs/gate_detector.npy
```

学習コマンドは Gazebo 内の異なるゲート付近に機体を配置し、飛行モデルを使わずに教師付き画像を収集する。コースのレール形状と露光時刻のカメラ姿勢から各画素のラベルを計算し、走査線の横ずれをラベルにも反映する。教師姿勢はラベル生成時だけ worker が出力する。学習結果は色相・彩度からゲート画素らしさを返す分類表で、推論時の輪郭抽出・PnP は基準検出器と共通である。

既定では hairpin で学習し、chicane で基準器と学習器を比較する。`matched`、`missed`、`extra` は四隅が平均 5 px 以内で一致した開口数、未検出数、余分な検出数。`mean_corner_px` は一致例の平均角点誤差、`mean_position_m` は既知の姿勢に位置ずれを加えた事前値から推定できた例の平均位置誤差である。いずれもシミュレーション内の指標である。

既存の PPO 操縦学習は `make train` を使用する。物理・指令周期は実行環境と共通。PPO は遅延付きの映像・IMU から観測を生成し、画像検出器は上記の教師付き学習で個別に訓練する。以前の 50 Hz 用操縦モデルを読み込めるが、指令の保持時間が変わるため走行結果は再評価する。

## Web での実行と再生

`make start` で起動し、`http://127.0.0.1:8766` の実行モードで「シミュレーション」を選ぶ。制御モデルと実行秒数を指定して開始すると、準備中・実行中・保存中の進捗を表示する。実行中にページを再読み込みしても同じジョブを監視できる。

終了後は録画を再生・シークして、撮影時刻に対応するスティック指令、推定の有効性、指令元を確認できる。指令元が「推定無効」「推定期限切れ」の区間は固定スティックである。新規録画は H.264 MP4 で保存する。以前の mp4v 録画は初回再生時に同じディレクトリにブラウザ用コピーを作る。

## 学習に同じ遅延を適用する

「パラメータセットを編集」→「シミュレーション共通遅延」で映像・IMU・スティックの遅延をミリ秒単位で指定する。JSON の対応キーは `settings.delays_ms.camera`、`telemetry`、`sticks`。Web 実行と `make sim` はこの設定を読み、CLI で明示した遅延はその実行だけ上書きする。

学習では必ず正の遅延を適用する。全エピソードで実行時と同じ Gazebo センサー、配信キュー、検出器、EKF を使う。初期推定は既知の発進条件から始め、推定が無効なときは実行時と同じ固定指令を送る。真値は採点と通過判定に使用する。この方式では `truth_steps` は機体ランダム化の開始時点を決める。設定した指令遅延にランダムな指令遅延を重ねることはない。

学習後の評価入力は評価セクションの `source` で決まる。
