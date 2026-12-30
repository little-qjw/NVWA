<div align="center">

# NVWA

**Native 3D Human Generation with Geometry-Aligned Soft Rigging from a Single Image**

Jiaqi Wang<sup>&#42;</sup>, Jiahe Zhu<sup>&#42;</sup>, Jing Tian, Jiawei Zhang, Zhiyang Liang, Yiyu Zhuang<sup>†</sup>, Hao Zhu<sup>†</sup>

Nanjing University · ICLR 2027

<sub><sup>&#42;</sup> Equal contribution &nbsp; <sup>†</sup> Corresponding authors</sub>

[Demo](#demo) · [Setup](#setup) · [Generation](#1-generate-a-character) · [Animation](#2-animate-a-character) · [Model files](pretrained/README.md) · [A-pose prompt](docs/apose_prompt.txt)

</div>

## Demo

### [Technical Demo](example/readme_demo/showcase.mp4?raw=1)

[![Technical Demo](example/readme_demo/nvwa-hero.jpg)](example/readme_demo/showcase.mp4?raw=1)

### [Creative Demo — A Night at the Museum](example/readme_demo/museum.mp4?raw=1)

[![Creative Demo — A Night at the Museum](example/readme_demo/nocturne.jpg)](example/readme_demo/museum.mp4?raw=1)

NVWA predicts a free-form surface and a semantic UV field together. The UV field
links clothing and body geometry to SMPL-X for soft rigging.

| Goal | Input | Entry point | Main result |
| --- | --- | --- | --- |
| [Generate](#1-generate-a-character) | One full-body photo in its original pose | `example_lora.py` | Textured GLB and turntable |
| [Animate](#2-animate-a-character) | One A-pose image and a motion | `example_nvwa.py` | Fitted SMPL-X model and MP4 |

<details>
<summary>Paper abstract</summary>

Generating high-fidelity, riggable 3D humans from a single image remains
challenging: native 3D models are limited by scarce training data, while
methods based on multi-view or video supervision often suffer from cross-view
inconsistency and unstable optimization. We introduce NVWA, a native 3D
generation framework trained directly on large-scale explicit 3D human assets.
This direct 3D supervision substantially improves geometric fidelity without
relying on multi-view distillation. NVWA also removes the constraints of
predefined parametric body topologies through **soft rigging**. It jointly
generates textured free-form geometry and a spatially aligned semantic
correspondence field, establishing per-vertex correspondences to a standard
rigging template while preserving loose garments, accessories, and full pose
controllability. To support scalable training, we introduce NVWA-100K, a
dataset of 100,000 high-fidelity textured human meshes. Experiments demonstrate
state-of-the-art generation fidelity and rigging quality.

</details>

## Setup

Use **Linux or WSL2**, an NVIDIA GPU and a driver compatible with CUDA 12.4.
Install Conda, Git, unzip, a C++ compiler, EGL and the **CUDA 12.4 toolkit**
including `nvcc`. The commands below target Ubuntu 22.04, Python 3.10 and
PyTorch 2.6.0. Use a Linux filesystem for the project and build directory.
Compiling the extensions requires a visible GPU and network access.

### Create the environment

From a fresh checkout or the extracted `NVWA/` directory, run the following.
If CUDA is installed elsewhere, set `CUDA_HOME` to that installation.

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
bash setup.sh --basic --flash-attn --cumesh --flexgemm --o-voxel --nvdiffrast --nvdiffrec
```

The Linux x86-64 PyPI build of PyTorch 2.6.0 includes CUDA 12.4 support.
The pip setting isolates the install from machine-specific configuration.
Optionally set `PIP_FIND_LINKS` to a local wheel directory before installation.
This also works for the [FlashAttention 2.7.3 release](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.7.3).
Use the CPython 3.10 Linux x86-64 wheel for CUDA 12, Torch 2.6 and
`cxx11abiFALSE` with the PyTorch build above.
In a new terminal, activate `nvwa` and repeat the exports above. Check that
`nvcc --version` reports CUDA 12.4, especially on systems with multiple toolkits.

### Prepare models

Put `NVWA-1024-weights.zip` beside the `NVWA/` directory. Extract the six
NVWA checkpoints from the repository root.

```bash
unzip -n ../NVWA-1024-weights.zip
```

The archive contains only NVWA weights. Obtain access to the
[base models](pretrained/README.md#base-models-for-generation) and choose one way
to provide them.

| Available models | What to do |
| --- | --- |
| Local model files | Copy the authorized snapshots into the [documented paths](pretrained/README.md). Check that symlinks resolve on this machine. |
| Download from Hugging Face | Run `hf auth login` and then `python check_setup.py --download-base`. |

For animation, also install [SMPL-X and VPoser](pretrained/README.md#additional-assets-for-animation).
Run the file, checksum, import and GPU checks before inference.

```bash
python check_setup.py --verify
```

## 1. Generate a character

Use the bundled example below or replace the input with your own photo.
No pose editing is required for static generation.

```bash
python example_lora.py --input-image example/static_generation/wild_00027.png --gpu-id 0
```

Open `outputs/wild_00027/wild_00027_sample.glb` to inspect the textured mesh.
The same folder contains the semantic UV mesh and two turntable videos.

## 2. Animate a character

This command generates, fits, rigs and animates the character. You can start
here without running the static generation example.

<img src="docs/nvwa.gif" width="100%" alt="A-pose input, rotating PBR render, aligned semantic UV mesh and the avatar performing an AMASS kick">

**First run.** The repository includes an edited A-pose image. Supply an
AMASS SMPL-X motion from your own [AMASS](https://amass.is.tue.mpg.de/)
installation. Set `MOTION` to the local NPZ path. The example samples every
fourth frame of a 120 FPS clip and writes a 30 FPS video.

```bash
python check_setup.py --animation
MOTION="/path/to/0017_WushuKicks001_stageii.npz"
python example_nvwa.py --input-image example/reproduction/wild_00025.png \
  --gpu-id 0 --animate --motion "$MOTION" \
  --start-frame 72 --end-frame 312 --frame-stride 4 --output-fps 30
```

For the example motion, open
`outputs/wild_00025/results/0017_WushuKicks001_stageii/0017_WushuKicks001_stageii.mp4`.
For another motion, adjust the frame range, stride and frame rate to match
the clip. Omit the frame range to use the full sequence.

**Your own character.** Upload the original photo to ChatGPT and paste the
[A-pose editing prompt](docs/apose_prompt.txt). Keep the complete person in
frame and check the gaps between the arms, torso and legs. Save the edited
image under a new filename and use it as `--input-image`.

**Video motion.** With LHM and its model assets installed, replace the motion
argument with `--motion /path/to/video.mp4 --lhm-root /path/to/LHM`.
Use a video-appropriate frame range and rate.

### Outputs

Both commands default to `./outputs/`. Add `--output-dir "/path/to/my results"`
to either command. Set `--animation-output-dir /path/to/videos` to change only
the animation folder. The image and motion names below omit the extension.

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

The animation pipeline resumes completed stages by filename. Use a new
output directory when replacing an input or changing the motion settings.
Use `--force` only to recompute existing outputs.

## Third-party components

This repository includes inference components derived from TRELLIS.2 and
O-Voxel. Their licenses and attribution files are retained. Obtain pretrained
weights, SMPL-X, VPoser, AMASS and LHM under their respective terms.
