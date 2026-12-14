#!/bin/bash
# Run a script on the NVIDIA GPU with the venv's pip-installed CUDA libraries on the library path.
# usage: ./run_gpu.sh edge/run_workflow.py --src 0
cd "$(dirname "$0")"
VENV=$(realpath "${VENV:-.venv}")
export LD_LIBRARY_PATH=$(ls -d "$VENV"/lib/python3*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')$LD_LIBRARY_PATH
# use the torch backend, the one the line was measured on (~10 fps end to end on an RTX A2000)
export DISABLED_INFERENCE_MODELS_BACKENDS=${DISABLED_INFERENCE_MODELS_BACKENDS:-onnx,trt}
exec $VENV/bin/python -I -u "$@"
