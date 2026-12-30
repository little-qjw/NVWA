# Models for NVWA 1024

Run all commands from the repository root. Keep the code archive and
`NVWA-1024-weights.zip` separate. The six NVWA checkpoints occupy about
24.1 GiB after extraction. Allow additional space for base models, the
Python environment, build files and results.

## NVWA weights

Place the archive and its checksum one directory above the repository.

```bash
(cd .. && sha256sum -c NVWA-1024-weights.zip.sha256)
unzip -n ../NVWA-1024-weights.zip
sha256sum -c pretrained/NVWA/SHA256SUMS
```

Use a fresh checkout if an old checkpoint has the same name. The `-n`
option preserves existing files. Stop if a checksum fails.

```text
pretrained/NVWA/
├── shape_flow.pt
├── texture_flow.pt
├── uv_flow_1024.pt
├── sparse_structure_flow.pt
├── shape_decoder.pt
├── texture_decoder.pt
└── SHA256SUMS
```

The 1024 pipeline uses the TRELLIS.2 texture decoder as its UV decoder.
The [default configuration](../configs/inference_weights.example.json)
already points to these files. For custom paths, copy the configuration to
`configs/inference_weights.json` or pass `--weights-config` to either entry
point. Paths inside a JSON file resolve relative to that file. A local
configuration takes precedence over the default.

## Base models for generation

Obtain access to [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B),
[the sparse decoder](https://huggingface.co/microsoft/TRELLIS-image-large),
[DINOv3 ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
and [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) under their respective
terms. Accept any required access requests using your own account. The
background model loads Python code from the specified RMBG revision.

```bash
hf auth login
python check_setup.py --download-base --verify
```

The download command requests just the assets used by the 1024 pipeline.
If a download is denied, check access on the relevant model page.
For an offline machine, transfer your authorized snapshots to the same
locations and run `python check_setup.py --verify` without the download flag.

```text
pretrained/
├── TRELLIS.2-4B/
│   ├── pipeline.json
│   ├── ckpts/                     # paired JSON and safetensors files
│   └── microsoft/TRELLIS-image-large/ckpts/
│       ├── ss_dec_conv3d_16l8_fp16.json
│       └── ss_dec_conv3d_16l8_fp16.safetensors
├── facebook/dinov3-vitl16-pretrain-lvd1689m/
│   ├── config.json
│   └── model.safetensors
└── briaai/RMBG-2.0/               # config, weights and model Python files
```

The checker validates this local layout. Inference also supports Hub cache
lookups when local snapshots are absent. To require offline operation,
set `export HF_HUB_OFFLINE=1` after preparing all models.

## Check the installation

Run `python check_setup.py --verify` to check the six NVWA checkpoints,
the local base-model layout, imports and CUDA availability. Then run the
[generation example](../README.md#1-generate-a-character) and open the
textured GLB. For a complete generation and motion test, follow the
[animation example](../README.md#2-animate-a-character).

## Additional assets for animation

Get the neutral SMPL-X model in NPZ format, its UV template and the VPoser
v2 release from the [SMPL-X project](https://smpl-x.is.tue.mpg.de/).
Keep the VPoser configuration YAML together with its snapshots.

```text
pretrained/SMPLX-Params/
├── models/
│   ├── smplx/SMPLX_NEUTRAL.npz
│   └── smplx_uv.obj
└── V02_05/
    ├── V02_05.yaml
    └── snapshots/*.ckpt
```

For animation, edit the original photo with the
[A-pose editing prompt](../docs/apose_prompt.txt) first. Save the edited image as
`person_apose.png`. For a quick test, use the bundled
`example/reproduction/wild_00025.png`, which is already in A-pose.

```bash
python check_setup.py --animation
python example_nvwa.py --input-image person_apose.png \
  --gpu-id 0 --animate --motion /path/to/motion_stageii.npz --end-frame 24
```

Supply a motion file from your own [AMASS](https://amass.is.tue.mpg.de/)
installation or use LHM as described in the [main guide](../README.md).
The weight archive excludes third-party models, source photos and motions.
Use trusted checkpoints and fitting files. For custom SMPL-X paths, pass
`--smplx-assets /path/to/SMPLX-Params` to `example_nvwa.py`.
