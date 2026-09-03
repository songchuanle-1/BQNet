# EvoQ3D

## Evolving Feature-and-Anchor Query States for 3D Referring Expression Segmentation

Official implementation of **EvoQ3D** for 3D Referring Expression Segmentation
(3D-RES) and generalized 3D Referring Expression Segmentation (3D-GRES).

EvoQ3D represents each query with a semantic feature state and a 3D spatial
anchor, then refines both across decoder layers. The framework is designed to
improve multimodal evidence acquisition, geometry-conditioned query
interaction, and the optimization of difficult foreground-background query
pairs.

![EvoQ3D framework](docs/evoq3d_framework.png)

## Highlights

- **Progressive Multimodal Knowledge Learning (PMKL)** progressively aligns
  text, point-cloud, and multi-view image features before query grounding.
- **Dual Factor Block (DFB)** combines learned feature affinity with
  anchor-distance modulation and updates query anchors across layers.
- **Bidirectional Hard Query Point Mining (BHQM)** emphasizes difficult
  foreground-background query pairs during training without adding inference
  cost.
- A unified decoder supports conventional single-target 3D-RES and generalized
  zero-, single-, and multi-target 3D-GRES.

## Results

| Benchmark | Task | Acc@0.25 | Acc@0.5 | mIoU |
| --- | --- | ---: | ---: | ---: |
| ScanRefer | 3D-RES | 61.4 | 56.2 | 50.9 |
| Multi3DRefer | 3D-GRES | 71.6 | 53.0 | 53.2 |

## Repository Status

The repository was previously named `BQNet`. The current public snapshot still
uses the legacy `bqnet/` package and `configs/BQNet_*.yaml` configuration names.
These names remain valid for the commands below. The reorganized paper
implementation, preprocessing utilities, and analysis scripts will be added in
a subsequent code release.

## Installation

The current snapshot was developed with:

- Python 3.8
- PyTorch 1.12.1
- CUDA 11.3

Create the environment and clone the repository:

```bash
conda create -n EvoQ3D python=3.8
conda activate EvoQ3D

git clone https://github.com/songchuanle-1/EvoQ3D.git
cd EvoQ3D
```

Install the main dependencies:

```bash
pip install spconv-cu113
pip install https://data.pyg.org/whl/torch-1.12.0%2Bcu113/torch_scatter-2.0.9-cp38-cp38-linux_x86_64.whl
pip install -r requirements.txt
```

Install EvoQ3D and the pointgroup operations:

```bash
sudo apt-get install libsparsehash-dev
python setup.py develop

cd bqnet/lib
python setup.py develop
cd ../..
```

### Segmentator

Install [segmentator](https://github.com/Karbo123/segmentator), then compile its
C++ extension:

```bash
cd segmentator/csrc
mkdir -p build && cd build
cmake .. \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
  -DPYTHON_INCLUDE_DIR="$(python -c 'from distutils.sysconfig import get_python_inc; print(get_python_inc())')" \
  -DPYTHON_LIBRARY="$(python -c 'import distutils.sysconfig as sysconfig; print(sysconfig.get_config_var("LIBDIR"))')" \
  -DCMAKE_INSTALL_PREFIX="$(python -c 'from distutils.sysconfig import get_python_lib; print(get_python_lib())')"
make && make install
```

When `libsparsehash-dev` cannot be installed system-wide:

```bash
wget https://github.com/sparsehash/sparsehash/archive/refs/tags/sparsehash-2.0.4.tar.gz
tar -xzf sparsehash-2.0.4.tar.gz
cd sparsehash-sparsehash-2.0.4
./configure --prefix="$HOME/.local"
make
make install
export CPLUS_INCLUDE_PATH="$HOME/.local/include:$CPLUS_INCLUDE_PATH"
export LIBRARY_PATH="$HOME/.local/lib:$LIBRARY_PATH"
```

### PointNet++ and PyTorch3D

```bash
cd pointnet2
python setup.py install --user
cd ..
```

Install a PyTorch3D build compatible with the selected PyTorch and CUDA
versions. When a suitable wheel is unavailable:

```bash
git clone https://github.com/facebookresearch/pytorch3d.git
cd pytorch3d
pip install -e .
cd ..
```

Install the language parser:

```bash
pip install spacy==3.7.5 pydantic==2.10.6
pip install /path/to/en_core_web_sm-3.7.1.tar.gz
```

## Data Preparation

Prepare the ScanNet v2 scans, ScanRefer annotations, Multi3DRefer annotations,
and projected CLIP features with the following structure:

```text
EvoQ3D/
└── data/
    ├── scannetv2/
    │   ├── scans/
    │   ├── train/
    │   ├── val/
    │   └── processed/
    ├── scanrefer/
    │   ├── ScanRefer_train_new.json
    │   └── ScanRefer_val_new.json
    └── multi3drefer/
        ├── multi3drefer_train.json
        └── multi3drefer_val.json
```

Available data resources:

- [Prepared data](https://pan.baidu.com/s/17QjG11xik8WsTS-u20202w?pwd=yayh)
- [ScanRefer annotations](https://pan.baidu.com/s/1dayGht2PFqz8kx--Q2cZhA?pwd=n9s4)
- [Multi3DRefer annotations](https://pan.baidu.com/s/19nwg8175aSODXiqT7VAxrg?pwd=caf5)
- [Projected CLIP features](https://pan.baidu.com/s/11eeMZEeS0t7LZIeBDD_k1g?pwd=c8ct)

## Pretrained Backbone

Download the
[SPFormer pretrained backbone](https://pan.baidu.com/s/1it4h_M-9eIMXAsC2rSn7Dw?pwd=yy3x)
and set the `pretrain` field in the configuration to the downloaded checkpoint.

## Training

```bash
# ScanRefer / 3D-RES
python tools/train.py configs/BQNet_res.yaml --gpu_id 0

# Multi3DRefer / 3D-GRES
python tools/train.py configs/BQNet_gres.yaml --gpu_id 0
```

## Evaluation

```bash
# ScanRefer / 3D-RES
python tools/test.py configs/BQNet_res.yaml \
  --checkpoint /path/to/best_res.pth --gpu_ids 0

# Multi3DRefer / 3D-GRES
python tools/test.py configs/BQNet_gres.yaml \
  --checkpoint /path/to/best_gres.pth --gpu_ids 0
```

## Model Weights

| Benchmark | Task | Weights |
| --- | --- | --- |
| ScanRefer | 3D-RES | [Download](https://pan.baidu.com/s/1kRfm6s_aEmHU7cycf1uCTw?pwd=6hkb) |
| Multi3DRefer | 3D-GRES | [Download](https://pan.baidu.com/s/1u2sUramI2KyUvI-Io6FcKQ?pwd=tqc2) |

## Citation

The BibTeX entry will be added when the paper is publicly available.

## Acknowledgements

This project builds on ideas and code from
[MDIN](https://github.com/sosppxo/MDIN),
[MaskClustering](https://github.com/PKU-EPIC/MaskClustering),
[ReLA](https://github.com/henghuiding/ReLA),
[M3DRef-CLIP](https://github.com/3dlg-hcvc/M3DRef-CLIP),
[EDA](https://github.com/yanmin-wu/EDA),
[SceneGraphParser](https://github.com/vacancy/SceneGraphParser),
[SoftGroup](https://github.com/thangvubk/SoftGroup),
[SSTNet](https://github.com/Gorilla-Lab-SCUT/SSTNet),
[SPFormer](https://github.com/sunjiahao1999/SPFormer), and
[IPDN](https://github.com/80chen86/IPDN). We thank the authors for making their
work publicly available.
