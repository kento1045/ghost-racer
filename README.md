# Ghost Racer

## 実行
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
