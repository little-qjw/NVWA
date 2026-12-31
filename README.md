<div align="center">

# NVWA

### Native 3D Human Generation with<br>Geometry-Aligned Soft Rigging from a Single Image

Jiaqi&nbsp;Wang<sup>&#42;</sup> · Jiahe&nbsp;Zhu<sup>&#42;</sup> · Jing&nbsp;Tian · Jiawei&nbsp;Zhang · Zhiyang&nbsp;Liang · Yiyu&nbsp;Zhuang<sup>†</sup> · Hao&nbsp;Zhu<sup>†</sup>

**Nanjing University** &nbsp;·&nbsp; **ICLR 2027**<br>
<sub>&#42; Equal contribution &nbsp;&nbsp; † Corresponding authors</sub>

</div>

<table>
  <tr>
    <td align="center" valign="top" width="50%">
      <a href="example/readme_demo/showcase.mp4?raw=1"><img src="example/readme_demo/nvwa-hero.jpg" width="100%" alt="NVWA demo featuring a figure in a flowing red robe"></a><br>
      <a href="example/readme_demo/showcase.mp4?raw=1"><strong>▶ Demo Video</strong></a><br>
      <sub>NVWA &nbsp;·&nbsp; 2:08</sub>
    </td>
    <td align="center" valign="top" width="50%">
      <a href="example/readme_demo/museum.mp4?raw=1"><img src="example/readme_demo/nocturne.jpg" width="100%" alt="A scene from A Night at the Museum"></a><br>
      <a href="example/readme_demo/museum.mp4?raw=1"><strong>▶ A Night at the Museum</strong></a><br>
      <sub>NVWA + Astra &nbsp;·&nbsp; 2:39</sub>
    </td>
  </tr>
</table>

**NVWA** is a native 3D generation framework that turns a single full-body image into a textured, animatable 3D human. Its **geometry-aligned soft rigging** decouples geometric generation from template constraints, enabling expressive modeling of loose garments and accessories while supporting riggability.

## Pipeline

<p align="center">
  <a href="docs/pipeline.jpg?raw=1"><img src="docs/pipeline.jpg" width="100%" alt="NVWA pipeline from a single image through sparse structure, geometry, texture and soft rigging generation to SMPL-X fitting, skinning and animation"></a>
</p>

## Key Contributions

- **Native 3D human generation.** We adapt a pretrained 3D generative model to clothed humans by training it directly on textured 3D meshes. This avoids inconsistencies between independently synthesized views and improves geometric fidelity on real-world photos.

- **Soft rigging.** NVWA jointly generates a free-form mesh and a semantic correspondence field aligned with its surface. The field maps each vertex to a rigging template, so the mesh can follow SMPL-X motion without sharing the template’s topology.

- **Scalable 3D human data.** We built a pipeline for synthesizing photorealistic 3D humans at scale. It produced **NVWA-100K**, one of the largest collections of textured 3D human meshes, with 100,000 high-fidelity models.

## Data Pipeline

<p align="center">
  <a href="docs/data-pipeline.png?raw=1"><img src="docs/data-pipeline.png" width="100%" alt="NVWA-100K data collection, filtering and 3D asset generation for 80,000 models in varied poses and 20,000 in A-pose"></a>
</p>

## 🛠️ Installation

### Prerequisites

- **System** — Linux or WSL2 with an NVIDIA GPU. Use a Linux filesystem for the project and build directory.
- **CUDA** — CUDA 12.4 toolkit with `nvcc` and a compatible driver.
- **Tools** — Conda, Git, unzip, a C++ compiler and EGL. Building the extensions requires GPU and network access.

### Environment

These commands target Ubuntu 22.04, Python 3.10 and PyTorch 2.6.0. Run them from the repository root. Adjust `CUDA_HOME` if needed.

```bash
conda create -y -n nvwa python=3.10 pip
conda activate nvwa

export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export PYOPENGL_PLATFORM=egl
export MAX_JOBS=4
export PIP_CONFIG_FILE=/dev/null

nvidia-smi
nvcc --version
python -m pip install torch==2.6.0 torchvision==0.21.0
bash setup.sh --basic --flash-attn --cumesh --flexgemm \
  --o-voxel --nvdiffrast --nvdiffrec
```

In a new terminal, activate `nvwa` and repeat the exports above.

<details>
<summary>CUDA and FlashAttention installation notes</summary>

The Linux x86-64 PyPI build of PyTorch 2.6.0 includes CUDA 12.4 support. Check that `nvcc --version` reports CUDA 12.4, especially if you have multiple toolkits installed.

`PIP_CONFIG_FILE=/dev/null` isolates the install from local pip configuration. To use a local wheel directory, set `PIP_FIND_LINKS` before installation. For [FlashAttention 2.7.3](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.7.3), choose the CPython 3.10 Linux x86-64 wheel for CUDA 12, Torch 2.6 and `cxx11abiFALSE`.

</details>

## 📦 Pretrained Weights

| Model | Resolution | Size on disk | Download |
| :--- | :---: | ---: | :--- |
| **NVWA-1024** | 1024³ | 24.1 GiB | Hugging Face (coming soon) |

1. Place the [six NVWA checkpoints and their checksums](pretrained/README.md#nvwa-weights) in `pretrained/NVWA/`.
2. Request access to the [base models](pretrained/README.md#base-models-for-generation).
3. For animation, also install [SMPL-X and VPoser](pretrained/README.md#additional-assets-for-animation).

Download the base models and verify the installation.

```bash
hf auth login
python check_setup.py --download-base --verify
```

## 🚀 Usage

| Task | Input | Output |
| :--- | :--- | :--- |
| **Generate** | One full-body photo | Textured GLB, UV mesh and turntable videos |
| **Animate** | One full-body photo and a driving video | Fitted SMPL-X model and animated MP4 |

### 1. Generate a 3D human

Use the bundled example or a full-body photo in its original pose.

```bash
python example_lora.py \
  --input-image example/static_generation/wild_00027.png --gpu-id 0
```

Open `outputs/wild_00027/wild_00027_sample.glb` to inspect the textured mesh.

### 2. Animate a 3D human

Use the bundled A-pose example or edit your photo with [our A-pose prompt](docs/apose_prompt.txt). The command below generates, fits, rigs and animates the character in one run.

#### Driving video

Install [LHM](https://github.com/aigc3d/LHM) and its model assets, then set the video and LHM paths below.

```bash
python check_setup.py --animation
python example_nvwa.py \
  --input-image example/reproduction/wild_00025.png \
  --gpu-id 0 --animate \
  --motion /path/to/video.mp4 --lhm-root /path/to/LHM
```

<details>
<summary><strong>AMASS motion (.npz)</strong></summary>

Set `MOTION` to a local SMPL-X sequence from [AMASS](https://amass.is.tue.mpg.de/). This example samples every fourth frame of a 120 FPS clip and writes a 30 FPS video.

```bash
python check_setup.py --animation
MOTION="/path/to/0017_WushuKicks001_stageii.npz"
python example_nvwa.py \
  --input-image example/reproduction/wild_00025.png \
  --gpu-id 0 --animate --motion "$MOTION" \
  --start-frame 72 --end-frame 312 --frame-stride 4 --output-fps 30
```

For this motion, open `outputs/wild_00025/results/0017_WushuKicks001_stageii/0017_WushuKicks001_stageii.mp4`. For other clips, adjust the frame range, stride and frame rate. Omit the frame range to use the full sequence.

</details>

### Outputs

Both commands write to `./outputs/` by default. Use `--output-dir` to change the root directory or `--animation-output-dir` to change only the animation folder.

<details>
<summary>Output files and directory structure</summary>

```text
outputs/
├── <image>/
│   ├── <image>_sample.glb            textured character
│   ├── <image>_uv.glb                semantic field
│   ├── <image>_video.mp4             turntable
│   ├── <image>_uv_video.mp4          semantic turntable
│   ├── pipeline_logs/                end-to-end stage logs
│   └── results/<motion>/<motion>.mp4
└── smplx/<image>/
    ├── optimized_smplx.obj
    └── optimized_params.pkl
```

</details>

The animation pipeline resumes completed stages by filename. Use a new output directory when changing the input or motion settings. Use `--force` only to recompute existing outputs.

## 📄 Third-Party Components

This repository includes inference components derived from TRELLIS.2 and
O-Voxel. Their licenses and attribution files are retained. Obtain pretrained
weights, SMPL-X, VPoser, AMASS and LHM under their respective terms.

## 🙏 Acknowledgments

We thank the authors of the following projects for sharing their research, code, models, and data.

- [IDOL](https://yiyuzhuang.github.io/IDOL/)
- [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) and [O-Voxel](https://github.com/microsoft/TRELLIS.2/tree/main/o-voxel)
- [LHM](https://github.com/aigc3d/LHM)
- [SMPL-X](https://smpl-x.is.tue.mpg.de/), [VPoser](https://github.com/nghorbani/human_body_prior), and [AMASS](https://amass.is.tue.mpg.de/)
- [Robust Skin Weights Transfer via Weight Inpainting](https://github.com/rin-23/RobustSkinWeightsTransferCode)
- [DINOv3](https://github.com/facebookresearch/dinov3) and [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0)
- [nvdiffrast](https://github.com/NVlabs/nvdiffrast)
