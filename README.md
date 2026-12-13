# Ghost Racer

## Install

Ubuntu 22.04（Python 3.10）では、プロジェクトのルートディレクトリで以下を実行します。

```bash
sudo apt update
sudo apt install -y python3-venv

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

新しいターミナルを開いたときは、プロジェクトのルートディレクトリで
`source .venv/bin/activate` を実行して仮想環境を再度有効にします。
仮想環境を終了するには `deactivate` を実行します。

## Usage
学習を実行する。
```sh
.venv/bin/python train.py sim_env/tinywhoop_65mm.json sim_env/hairpin.json
```

最も良いモデルを選出する。
```sh
.venv/bin/python best_model.py models/tinywhoop_65mm
```

モデルを評価する。
```sh
.venv/bin/python evaluate_checkpoint.py models/tinywhoop_65mm/20000.zip
```

web 起動する。
```sh
make start
```

操作画面にアクセスする
[http://127.0.0.1:8766/](http://127.0.0.1:8766/) 


manual-simを起動する。
```sh
cd /Users/kento/Documents/projects/ghost-racer
.venv/bin/python web/drone_manual_sim/web_app.py
```
manual-simにアクセルする。
[http://127.0.0.1:8767/](http://127.0.0.1:8767/) 

### FPV動画の生成

manual-sim で「FPVログ記録開始」を押して飛行し、「記録終了・NPZ保存」で
`flight.npz` をダウンロードします。記録対象はARM中のシミュレーション時間です。
RESET・機体設定の再読み込みでも記録が終了します。タブを閉じる前に保存してください。

プロジェクト直下で以下を実行します（ログのパスは保存先に合わせて変更）。

```sh
.venv/bin/python -m pip install opencv-python-headless imageio-ffmpeg
.venv/bin/python -m sim_env.fpv_camera --log ~/Downloads/flight.npz
```

実行したディレクトリに変換開始時のローカル日時を付けて `analog_sim_YYYYMMDD_HHMMSS_ffffff.mp4` を保存します（末尾6桁はマイクロ秒）。
UIなしで640×480・60 FPS固定のMP4を生成します。標準は露光1/120秒・8サンプルです。
`--exposure 0` でブラーを無効化できます。ノイズなどの調整は `--help` を参照してください。

## 仕様書
[技術仕様書](docs/)
