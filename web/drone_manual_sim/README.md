# TinyWhoop Flight Lab

既存の `simulator.py` と `tinywhoop_65mm.json` をそのまま利用する、ローカル専用の軽量Webフライトシミュレータです。

## 起動（macOS / Linux）

`drone_web_app/` を既存の `simulator/` の直下に配置します。物理モデルとJSONは親ディレクトリの既存ファイルを使用します。

```text
simulator/
├── simulator.py
├── tinywhoop_65mm.json
└── drone_web_app/
    ├── web_app.py
    ├── index.html
    ├── app.js
    ├── requirements.txt
    └── README.md
```

以下は `simulator/` ディレクトリで実行します。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r drone_web_app/requirements.txt
python drone_web_app/web_app.py --hz 100
```

Chrome等で http://127.0.0.1:8767 を開いてください。`--hz 200`、`--port 8768`、`--model path/to/model.json` で変更できます。初期値は100Hz。終了はCtrl+Cです。

## USBプロポ

1. データ通信対応USBケーブルでPCとプロポを接続し、プロポ側でUSB Joystick/HIDモードを選択（対応機種のみ）。
2. ブラウザをクリックし、スティックを動かして認識させる。
3. チャンネル設定のAxis番号をRaw Axes表示で確認する。既定値は一般的なゲームパッドを仮定したものなので、機種に合わせて必ず修正する。
4. キャリブレーション開始 → 全軸を端から端まで動かす → 終了。Roll/Pitch/Yawが中央0、スロットル最低0・最高1となること、方向が正しいことを確認する。必要なら反転を切り替える。設定はデバイスID単位でブラウザに保存される。
5. スロットルを最低にしARMをクリック。FPVまたは追尾視点で操作する。DISARMで停止、RESETで初期化。

## 仕様・制約

- Pythonの固定ステップ物理演算を実時間でスケジュール。初期値100Hz。負荷による欠落stepを画面に表示する。
- 入力はGamepad APIを描画フレームごとにポーリングするため、100Hz入力を保証しない。WebSocketで状態を最大50Hz配信する。
- 3D表示はブラウザ内の透視投影描画（Canvas 2D）。外部CDNや3Dライブラリは不要。FPVカメラ角度の調整が可能。
- 床だけ簡易接触処理を追加。既存シミュレータに公開接触APIがないので、Web側アダプターから位置・速度の内部変数を補正する。飛行中の物理方程式は元のまま。ゲートは表示のみ。
- DISARM時はシミュレーションを一時停止する（実機の落下挙動は再現しない）。入力が350ms途絶した場合も停止。ページ非表示・フォーカス喪失でDISARM要求を送る。
- JSONの物理パラメータは仮定値。Betaflightの非線形Rates、電池電圧、空気抵抗、実機の制御特性は未再現。
- CSVは受信状態（最大50Hz、最大30,000サンプル）であり、全100Hz物理stepのログではない。角速度はbody FLU rad/s、QuaternionはWXYZ。スティックとヨー角速度の符号は元のシミュレータに従う。
- localhost以外には公開しない設計。USB JoystickとしてOS/ブラウザに認識されない機種には非対応。
