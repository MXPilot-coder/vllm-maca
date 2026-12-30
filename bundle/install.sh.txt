#!/usr/bin/env bash
# Install a side-by-side vLLM runtime on a MACA 3.3.0.15 C500 image.
set -euo pipefail

runtime_dir=${1:?Usage: bash install.sh NEW_RUNTIME_DIR}
base_python=${MXPILOT_PYTHON:-/opt/conda/bin/python}
export MACA_HOME=/opt/maca MACA_PATH=/opt/maca CMAKE_BUILD_PARALLEL_LEVEL=4

test "$(tr -d '[:space:]' < "$MACA_HOME/Version.txt")" = Version:3.3.0.15
"$base_python" -c 'import sys, torch; assert sys.version_info[:2] == (3, 10) and torch.__version__ == "2.8.0+metax3.3.0.2"'
mkdir "$runtime_dir"
cd "$runtime_dir"
mkdir wheels

fetch_verified() {
    local url=$1 destination=$2 sha=$3
    curl --fail --silent --show-error --location --retry 2 --connect-timeout 15 --max-time 600 "$url" -o "$destination.part"
    printf '%s  %s\n' "$sha" "$destination.part" | sha256sum -c -
    mv "$destination.part" "$destination"
}

vendor=https://repos.metax-tech.com/r/maca-pypi/packages
plugin=0.12.0+g9da6d9.d20260116.maca3.3.0.15.torch2.8
mcoplib=0.3.0+maca3.3.0.15.torch2.8
flashinfer=0.2.6+metax3.3.0.2torch2.8
wheel_tag=cp310-cp310-linux_x86_64.whl
for artifact in \
    "vllm-metax/$plugin/vllm_metax-$plugin-$wheel_tag|21d11f465a60c5d41b4e1114828d88715f8626d67768ad960dda2cd825d93702" \
    "mcoplib/$mcoplib/mcoplib-$mcoplib-$wheel_tag|0ac845e3bcac9bab32b9e4454938f36b8baed90b92fc2dd4ec7d4f92f90b534b" \
    "flashinfer/$flashinfer/flashinfer-$flashinfer-$wheel_tag|cae5cd346c5b87dbe7adc4aa83adc2c9ac4968cedcc66ae81867e8119543ead2"; do
    IFS='|' read -r path sha <<< "$artifact"
    fetch_verified "$vendor/$path" "wheels/${path##*/}" "$sha"
done

revision=4fd9d6a85c00ac0186aa9abbeff73fc2ac6c721e
fetch_verified "https://codeload.github.com/vllm-project/vllm/tar.gz/$revision" vllm.tar.gz \
    6501fb3dc7cc736359143c367b4da471a98ea181f7a661613cfa1d90bd454657
fetch_verified "$vendor/arctic-inference/0.1.1/arctic_inference-0.1.1.tar.gz" arctic_inference-0.1.1.tar.gz \
    36857e2fbe3ead34821a04be98dfab95086050c1e38199c8fdfe308234fdcf63

"$base_python" -m venv --system-site-packages venv
export PATH="$PWD/venv/bin:$PATH"
python="$PWD/venv/bin/python"
printf '%s\n' 'torch==2.8.0+metax3.3.0.2' 'transformers==4.57.3' > constraints.txt
pip_install() {
    "$python" -m pip --isolated install --disable-pip-version-check -c constraints.txt "$@"
}

pip_install 'setuptools>=77.0.3,<81.0.0' 'setuptools-scm>=8,<10' wheel \
    'cmake>=3.26.1,<4' nanobind==2.9.2 protobuf==5.29.5 'grpcio-tools<1.73'
# The base image can provide Ninja's Python metadata without a binary on PATH.
pip_install --ignore-installed --no-deps ninja
tar -xzf vllm.tar.gz
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.12.0 \
    "$python" -m pip --isolated wheel --no-build-isolation --no-deps "./vllm-$revision" --wheel-dir wheels
ARCTIC_INFERENCE_PRECOMPILED_OPS=0 \
    "$python" -m pip --isolated wheel --no-build-isolation --no-deps arctic_inference-0.1.1.tar.gz --wheel-dir wheels
pip_install wheels/*.whl
"$python" -m pip freeze --local > python-packages.txt
