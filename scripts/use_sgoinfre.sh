#!/bin/sh
# Configure optional large-file storage for development on 42 workstations.

SGOINFRE_ROOT="$HOME/sgoinfre/callmemaybe"

export SGOINFRE_ROOT
export UV_CACHE_DIR="$SGOINFRE_ROOT/uv-cache"
export UV_PROJECT_ENVIRONMENT="$SGOINFRE_ROOT/.venv"
export UV_PYTHON_INSTALL_DIR="$SGOINFRE_ROOT/python"
export HF_HOME="$SGOINFRE_ROOT/huggingface"

mkdir -p \
    "$UV_CACHE_DIR" \
    "$UV_PROJECT_ENVIRONMENT" \
    "$UV_PYTHON_INSTALL_DIR" \
    "$HF_HOME"

echo "CallMeMaybe development storage configured in $SGOINFRE_ROOT"
