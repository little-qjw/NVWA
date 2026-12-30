#!/usr/bin/env bash
set -eo pipefail
# Read Arguments
TEMP=`getopt -o h --long help,new-env,basic,flash-attn,cumesh,o-voxel,flexgemm,nvdiffrast,nvdiffrec -n 'setup.sh' -- "$@"`

eval set -- "$TEMP"

HELP=false
NEW_ENV=false
BASIC=false
FLASHATTN=false
CUMESH=false
OVOXEL=false
FLEXGEMM=false
NVDIFFRAST=false
NVDIFFREC=false
ERROR=false


if [ "$#" -eq 1 ] ; then
    HELP=true
fi

while true ; do
    case "$1" in
        -h|--help) HELP=true ; shift ;;
        --new-env) NEW_ENV=true ; shift ;;
        --basic) BASIC=true ; shift ;;
        --flash-attn) FLASHATTN=true ; shift ;;
        --cumesh) CUMESH=true ; shift ;;
        --o-voxel) OVOXEL=true ; shift ;;
        --flexgemm) FLEXGEMM=true ; shift ;;
        --nvdiffrast) NVDIFFRAST=true ; shift ;;
        --nvdiffrec) NVDIFFREC=true ; shift ;;
        --) shift ; break ;;
        *) ERROR=true ; break ;;
    esac
done

if [ "$ERROR" = true ] ; then
    echo "Error: Invalid argument"
    HELP=true
fi

if [ "$HELP" = true ] ; then
    echo "Usage: setup.sh [OPTIONS]"
    echo "Options:"
    echo "  -h, --help              Display this help message"
    echo "  --new-env               Create a new conda environment"
    echo "  --basic                 Install basic dependencies"
    echo "  --flash-attn            Install flash-attention"
    echo "  --cumesh                Install cumesh"
    echo "  --o-voxel               Install o-voxel"
    echo "  --flexgemm              Install flexgemm"
    echo "  --nvdiffrast            Install nvdiffrast"
    echo "  --nvdiffrec             Install nvdiffrec"
    exit 0
fi

# Get system information
WORKDIR=$(cd "$(dirname "$0")" && pwd)
cd "$WORKDIR"
EXTENSIONS=$(mktemp -d "${TMPDIR:-/tmp}/nvwa-build.XXXXXXXX")
echo "Building in $EXTENSIONS"
if command -v nvidia-smi > /dev/null; then
    PLATFORM="cuda"
elif command -v rocminfo > /dev/null; then
    PLATFORM="hip"
else
    echo "Error: No supported GPU found"
    exit 1
fi

if [ "$NEW_ENV" = true ] ; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda create -n nvwa python=3.10
    conda activate nvwa
    if [ "$PLATFORM" = "cuda" ] ; then
        pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
    elif [ "$PLATFORM" = "hip" ] ; then
        pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/rocm6.2.4
    fi
fi

# Pin the native sources and their submodules to the tested revisions.
retry_git() {
    local attempt
    for attempt in 1 2 3; do
        if git -c http.version=HTTP/1.1 "$@"; then return 0; fi
        if [ "$attempt" -lt 3 ]; then sleep "$((attempt * 3))"; fi
    done
    return 1
}

fetch_extension() {
    local target="$EXTENSIONS/$2"
    git init -q "$target"
    git -C "$target" remote add origin "$1"
    retry_git -C "$target" fetch --depth 1 origin "$3"
    git -C "$target" checkout --quiet --detach FETCH_HEAD
    retry_git -C "$target" submodule update --init --recursive --depth 1
}

if [ "$BASIC" = true ] ; then
    python -m pip install "setuptools>=70,<81" wheel ninja packaging
    python -m pip install -r requirements.txt
    python -m pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
    # VPoser runtime compatible with Python 3.10. Newer releases require 3.11.
    python -m pip install "https://github.com/nghorbani/human_body_prior/archive/4c246d8a83ce16d3cff9c79dcf04d81fa440a6bc.zip#sha256=e60efb6bfe3fb6831cc996fa0a065661a05104d0cc225e36077c78085f79c401"
fi

if [ "$FLASHATTN" = true ] ; then
    if [ "$PLATFORM" = "cuda" ] ; then
        python -m pip install flash-attn==2.7.3 --no-build-isolation
    elif [ "$PLATFORM" = "hip" ] ; then
        echo "[FLASHATTN] Prebuilt binaries not found. Building from source..."
        git clone --recursive https://github.com/ROCm/flash-attention.git "$EXTENSIONS/flash-attention"
        cd "$EXTENSIONS/flash-attention"
        git checkout tags/v2.7.3-cktile
        GPU_ARCHS=gfx942 python setup.py install #MI300 series
        cd "$WORKDIR"
    else
        echo "[FLASHATTN] Unsupported platform: $PLATFORM"
    fi
fi

if [ "$NVDIFFRAST" = true ] ; then
    if [ "$PLATFORM" = "cuda" ] ; then
        fetch_extension https://github.com/NVlabs/nvdiffrast.git nvdiffrast 253ac4fcea7de5f396371124af597e6cc957bfae
        python -m pip install "$EXTENSIONS/nvdiffrast" --no-build-isolation
    else
        echo "[NVDIFFRAST] Unsupported platform: $PLATFORM"
    fi
fi

if [ "$NVDIFFREC" = true ] ; then
    if [ "$PLATFORM" = "cuda" ] ; then
        fetch_extension https://github.com/JeffreyXiang/nvdiffrec.git nvdiffrec b296927cc7fd01c2ac1087c8065c4d7248f72da4
        python -m pip install "$EXTENSIONS/nvdiffrec" --no-build-isolation
    else
        echo "[NVDIFFREC] Unsupported platform: $PLATFORM"
    fi
fi

if [ "$CUMESH" = true ] ; then
    fetch_extension https://github.com/JeffreyXiang/CuMesh.git CuMesh 12289e1062f0603f2f0d0771b02e1395d247f26f
    python -m pip install "$EXTENSIONS/CuMesh" --no-build-isolation
fi

if [ "$FLEXGEMM" = true ] ; then
    fetch_extension https://github.com/JeffreyXiang/FlexGEMM.git FlexGEMM 6dd94a859c26ee8246888502eada3dd8ad85532e
    python -m pip install "$EXTENSIONS/FlexGEMM" --no-build-isolation
fi

if [ "$OVOXEL" = true ] ; then
    cp -r o-voxel "$EXTENSIONS/o-voxel"
    # Avoid rebuilding the same CuMesh and FlexGEMM dependencies a second time.
    if [ "$CUMESH" = true ] && [ "$FLEXGEMM" = true ]; then
        python -m pip install "$EXTENSIONS/o-voxel" --no-build-isolation --no-deps
    else
        python -m pip install "$EXTENSIONS/o-voxel" --no-build-isolation
    fi
fi
