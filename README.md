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

## 仕様書
[技術仕様書](docs/)
