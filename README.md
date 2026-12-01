# rsf_simulator

## 動作環境

- Ubuntu 24.04 / ROS 2 Jazzy / Gazebo Harmonic
- ワールドのメッシュはビルド時に [Releases](https://github.com/kyo0221/rsf_simulator/releases/tag/tc-2026) から取得する（ネットワークが必要）

## 起動

既定ではワールドだけを開き、`/clock` を出す。自分のロボットは `ros_gz_sim create` で置く。

```bash
ros2 launch rsf_simulator rsf_simulator.launch.py
```

## ワールドの選択

| `world` | 内容 |
|---|---|
| `tsukuba`（デフォルト）| つくばチャレンジ2026コース |
| `tsudanuma` | 津田沼キャンパス |
| `tsudanuma2-3` | 津田沼キャンパス 2 号館 3 階 |

```bash
ros2 launch rsf_simulator rsf_simulator.launch.py world:=tsudanuma
```

### つくばの地面テクスチャの作り直し

`world:=tsukuba` の地面は、国土地理院の航空写真に点群の反射強度で白線などを足した高精度テクスチャ（0.05 m/px、`models/tsukuba/materials/textures/tsukuba_aerial.jpg`）で、リポジトリに含まれている。作り直すときだけ次の手順を行う。

1. 高密度点群 `cleaned_dense_2p5cm_tsukuba_jgd2024_intensity.pcd`（2.5 cm、約 2 GB）を [map_tc26_gnss_ise-robotics](https://github.com/raucha/tc-datasets/tree/add-map) から入手し、`~/.cache/tc26_map/` に置く。
2. `python3 scripts/make_tsukuba_aerial.py [DENSE_PCD]`（要 numpy, opencv-python。空きメモリ 10 GB 程度）
3. `colcon build --packages-select rsf_simulator` で install 先へ反映する。

## boxF を起動

`robot:=boxf` で boxF の spawn と ROS bridge も起動する。ロボット記述と TF は `rsf_bringup` 側で起動する。

```bash
ros2 launch rsf_simulator rsf_simulator.launch.py robot:=boxf
```

ロボットを追加するには `models/<名前>/model.sdf` と `config/<名前>_bridge.yaml` を置き、`robot:=<名前>` で起動する。

## topic

`robot:=boxf` の場合の入出力。

| ROS トピック | 向き | 内容 |
|---|---|---|
| `/clock` | output | シミュレーション時刻 |
| `/rsf/hokuyo_cloud2` | output | 3D LiDAR の点群|
| `/rsf/rsf_odom` | output | オドメトリ(Gazebo の真値) |
| `/cmd_vel` | input | 速度指令 |

### rsf関連出力

| ROS トピック | 内容 |
|---|---|
| `/rsf/lio_lidar_rate_odom` | 点群と同じ時刻のセンサ姿勢|
| `/rsf/imu` | 実機の IMU 軸(y 鉛直・z 前方)に回した IMU、ジャイロバイアス付き |
| `/rsf/nav_sat_fix`、`/rsf/gpgga` | センサ位置から、作った GNSS |


## ライセンス

| 対象 | ライセンス |
|---|---|
| コード・設定・`models/boxf`・`worlds/tsudanuma2-3.sdf` など下記以外 | Apache-2.0（`LICENSE`） |
| `models/tsukuba`・`worlds/tsukuba.sdf` | CC BY-NC-SA 4.0。ISE Robotics の点群地図 [map_tc26_gnss_ise-robotics](https://github.com/raucha/tc-datasets/tree/add-map) を変換・改変したもの（`models/tsukuba/NOTICE`、`models/tsukuba/LICENSE`） |
| `models/tsudanuma`・`worlds/tsudanuma.sdf` | BSD 2-Clause, Copyright (c) 2014, Robot Design and Control Lab.。[open-rdc/orne-box](https://github.com/open-rdc/orne-box/tree/humble/3d) の点群地図を変換・改変したもの（`models/tsudanuma/NOTICE`、`models/tsudanuma/LICENSE`） |
