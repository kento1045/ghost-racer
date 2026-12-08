# Ghost Racer

Gazebo と Betaflight SITL の ACRO モードで、ゲートを順に通過する PPO 方策を学習します。学習と評価の入口は `learning/train.py` です。

## 実行
web 起動する。
```sh
make start
```

学習を実行する。
```sh
make train ARGS="--config configs/hairpin.json"
```

操作画面にアクセスする
[http://127.0.0.1:8766/](http://127.0.0.1:8766/) 

シミュレーションを実行する
```
make sim ARGS="--actor runs/model/hash/actor.pt"
```

## 仕様書
[技術仕様書](docs/)
