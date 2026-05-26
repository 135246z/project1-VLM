# VLM Semantic Mapping

离线版开放词汇语义地图 MVP：输入 RGB-D 序列、相机内参和每帧 `T_wc` 位姿，融合 2D 检测/分割结果，输出 object-level 语义地图、`object_database.json` 和目标查询结果。

## 数据格式

```text
data/scene_001/
├── rgb/000000.png
├── depth/000000.png
├── camera_intrinsic.json
└── poses/000000.txt
```

`camera_intrinsic.json`:

```json
{
  "width": 1280,
  "height": 720,
  "fx": 910.2,
  "fy": 909.8,
  "cx": 640.1,
  "cy": 360.3,
  "depth_scale": 1000.0
}
```

每个 pose 文件是 4x4 `T_wc` 矩阵。若 SLAM 输出 `T_cw`，先取逆再放入这里。

## Docker 环境

推荐用 Docker 隔离依赖，避免污染本机 conda/base 环境。

基础开发环境：

```bash
docker compose build app
docker compose run app pytest -q
```

进入容器：

```bash
docker compose run app
```

运行基础建图管线：

```bash
docker compose run app python scripts/02_build_map.py --config configs/config.yaml
docker compose run app python scripts/03_query_object.py --database outputs/object_database.json --query chair
```

GPU + VLM 环境：

```bash
docker compose --profile gpu build gpu
docker compose --profile gpu run gpu python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
PY
```

如果 CUDA 可用，再运行自动检测/分割：

```bash
docker compose --profile gpu run gpu \
  python scripts/01_detect_segment.py --config configs/config.yaml --backend langsam --prompt "chair"
```

推荐创建一个长期 GPU 容器，后续反复进入这个容器使用：

```bash
docker compose --profile gpu run --name vlm-gpu-shell --detach gpu sleep infinity
docker start -ai vlm-gpu-shell
```

在另一个终端直接执行命令：

```bash
docker exec -it vlm-gpu-shell bash
docker exec vlm-gpu-shell pytest -q
docker exec vlm-gpu-shell python scripts/01_detect_segment.py --config configs/config.yaml --backend langsam --prompt "chair"
```

说明：`data/`、`outputs/`、`models/`、`checkpoints/` 不会被复制进镜像。GPU 容器会把模型缓存写到 `models/huggingface/` 和 `models/torch/`，后续重复运行时不用反复下载权重。

## D455 数据准备

D455 可以直接采集 RGB 和深度，但它不是定位相机，不能单独输出全局 `T_wc` 轨迹。轨迹需要你离线跑 ORB-SLAM3、RTAB-Map 或其他 RGB-D/VIO/SLAM 系统，再把轨迹转换成 `poses/*.txt`。

采集 D455 对齐 RGB-D：

```bash
docker compose --profile d455 build d455
docker compose --profile d455 run --name d455-capture d455 \
  python scripts/05_capture_d455_rgbd.py \
  --scene-dir data/scene_001 \
  --num-frames 300 \
  --width 1280 --height 720 --fps 30
```

输出：

```text
data/scene_001/
├── rgb/000000.png
├── depth/000000.png
├── camera_intrinsic.json
└── frame_timestamps.csv
```

单帧或几何调试时可以临时写单位位姿：

```bash
docker compose --profile d455 run --name d455-capture-debug d455 \
  python scripts/05_capture_d455_rgbd.py --scene-dir data/debug_scene --num-frames 1 --identity-poses
```

注意：`--identity-poses` 只用于验证深度反投影，不是真实轨迹恢复。

把 SLAM 输出的 TUM 轨迹转换成逐帧 `T_wc`：

```bash
docker exec vlm-gpu-shell python scripts/06_prepare_poses_from_tum.py \
  --scene-dir data/scene_001 \
  --trajectory outputs/slam_trajectory_tum.txt \
  --max-dt 0.03
```

TUM 轨迹格式：

```text
timestamp tx ty tz qx qy qz qw
```

如果你的 SLAM 输出是 `T_cw`，加上：

```bash
--input-is-tcw
```

准备好 `rgb/`、`depth/`、`camera_intrinsic.json` 和 `poses/` 后，就可以继续运行 VLM 检测和建图。

## 本机安装

如果不用 Docker，也可以本机安装。但 VLM 依赖较重，建议优先使用 Docker。

```bash
python -m pip install -e ".[dev]"
```

Open3D 可视化：

```bash
python -m pip install -e ".[vis]"
```

真实开放词汇检测/分割后端可选安装：

```bash
python -m pip install -e ".[vlm]"
```

D455 采集可选安装：

```bash
python -m pip install -e ".[realsense]"
```

## 运行

如果已有检测和 mask，可直接建图：

```bash
python scripts/02_build_map.py --config configs/config.yaml
python scripts/03_query_object.py --database outputs/object_database.json --query chair
```

检测结果默认读取：

```text
outputs/detections/000000.json
outputs/masks/000000_chair_0.png
```

检测 JSON 示例：

```json
[
  {
    "label": "chair",
    "score": 0.82,
    "box_xyxy": [100, 120, 260, 360],
    "mask_path": "outputs/masks/000000_chair_0.png"
  }
]
```

如果安装了 `lang-sam`，可先运行：

```bash
python scripts/01_detect_segment.py --config configs/config.yaml --backend langsam --prompt "chair"
```

## 验证

```bash
pytest -q
```
