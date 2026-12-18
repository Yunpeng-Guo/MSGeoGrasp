# MSGeoGrasp: A 6-DoF Grasp Detection Based on Multi-Scale Feature and Geometric Enhancement

**基于多尺度特征与几何增强的六自由度抓取检测**

MSGeoGrasp 在 [EconomicGrasp](https://github.com/iSEE-Laboratory/EconomicGrasp) 的基础上，融合四个尺度的圆柱邻域特征，并结合法向量、曲率和空间分散度预测抓取位姿。

![MSGeoGrasp 整体框架](imgs/framework.png)

## 论文结果

GraspNet-1Billion 上的 AP（%）。CD 表示碰撞过滤。

| 相机 | 方法 | Seen | Similar | Novel | 平均 AP |
|---|---|---:|---:|---:|---:|
| RealSense | MSGeoGrasp | 72.93 | 62.86 | 27.09 | 54.29 |
| RealSense | MSGeoGrasp + CD | 74.02 | 63.90 | 27.44 | 55.12 |
| Kinect | MSGeoGrasp | 64.69 | 50.71 | 18.94 | 44.78 |
| Kinect | MSGeoGrasp + CD | 66.41 | 52.50 | 19.90 | 46.27 |

## 环境配置

环境为 Ubuntu 24.04、Python 3.10、PyTorch 2.8.0、CUDA 12.9 和 MinkowskiEngine 0.5.4。

在项目根目录打开 Bash，依次执行以下命令。

**1. 创建环境**

请先安装 Conda、NVIDIA 驱动和 CUDA Toolkit 12.9。以下示例使用 GCC 11 和 G++ 11，请按实际安装位置修改 `CUDA_HOME`。

```bash
sudo apt update
sudo apt install -y build-essential git gcc-11 g++-11

conda create -n msgeograsp python=3.10 pip -y
conda activate msgeograsp
conda install -c conda-forge openblas-devel -y
export CC=gcc-11
export CXX=g++-11
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
```

**2. 安装 PyTorch**

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install numpy==1.23.4 setuptools==59.8.0 wheel==0.45.1 ninja
```

**3. 编译 MinkowskiEngine**

```bash
project="$PWD"
deps=$(mktemp -d)
export MAX_JOBS=4
git clone https://github.com/NVIDIA/MinkowskiEngine.git "$deps/MinkowskiEngine"
(
  set -e
  cd "$deps/MinkowskiEngine"
  git checkout 02fc608bea4c0549b0a7b00ca1bf15dee4a0b228
  git apply "$project/patches/minkowski-nvtx.patch"
  python setup.py install --blas=openblas \
    --blas_include_dirs="$CONDA_PREFIX/include" --blas_library_dirs="$CONDA_PREFIX/lib"
)
```

**4. 安装 GraspNetAPI 和其余依赖**

```bash
git clone https://github.com/graspnet/graspnetAPI.git "$deps/graspnetAPI"
(
  set -e
  cd "$deps/graspnetAPI"
  git checkout bd6783c3effdebd895abfba8b96dc22a42ec3b5a
  git apply "$project/patches/graspnet-dependencies.patch"
  python -m pip install . -r "$project/requirements.txt"
)
```

**5. 编译并安装 PointNet2 和 KNN**

在已激活的 `msgeograsp` 环境中，从项目根目录执行以下命令。

```bash
(cd libs/pointnet2 && python setup.py install)
(cd libs/knn && python setup.py install)
python -c "import torch, pointnet2._ext, knn_pytorch.knn_pytorch; print('OK')"
```

安装完成后，新终端中执行 `conda activate msgeograsp` 即可使用这两个算子。

## 数据准备

将数据路径改为 [GraspNet-1Billion](https://graspnet.net/) 中包含 `scenes/` 的目录。

```bash
export GRASPNET_ROOT=/path/to/graspnet
cam=realsense  # 或 kinect
```

## 预训练权重

- [MSGeoGrasp-kinect](https://github.com/Yunpeng-Guo/MSGeoGrasp/releases/download/v1.0.0/kinect_msgeo.pt)
- [MSGeoGrasp-realsense](https://github.com/Yunpeng-Guo/MSGeoGrasp/releases/download/v1.0.0/realsense_msgeo.pt)

## 评测

将预训练权重放入 `weights/`，分别评测关闭和开启碰撞过滤的结果。

```bash
bash scripts/evaluate.sh "$cam" "weights/${cam}_msgeo.pt" "runs/$cam/eval"
bash scripts/evaluate.sh "$cam" "weights/${cam}_msgeo.pt" "runs/$cam/eval_cd" --cd
```

## 训练

训练程序先学习多尺度特征 10 轮，再加入几何增强模块微调 8 轮，每轮保存一次检查点。

```bash
python -m dataset.generate_graspness --dataset_root "$GRASPNET_ROOT" --camera_type "$cam"
python -m dataset.generate_economic --dataset_root "$GRASPNET_ROOT" --camera_type "$cam"
python train.py --dataset_root "$GRASPNET_ROOT" --camera "$cam" --log_dir "runs/$cam/train"
```

中断后可从最近完成的一轮继续训练。

```bash
python train.py --dataset_root "$GRASPNET_ROOT" --camera "$cam" --log_dir "runs/$cam/train" --resume
```

指定旧检查点时，添加 `--checkpoint_path 路径` 并使用新的日志目录。

## 引用

```bibtex
@inproceedings{guo2026msgeograsp,
  title = {{MSGeoGrasp}: A {6-DoF} Grasp Detection Based on Multi-Scale Feature and Geometric Enhancement},
  author = {Guo, Yunpeng and Zhang, Jing and Su, Jie and Yang, Junzheng and Zhang, Tianchi},
  booktitle = {2026 International Joint Conference on Neural Networks},
  publisher = {IEEE},
  pages = {1--6},
  year = {2026}
}
```
