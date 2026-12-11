#!/bin/sh
# LightGBM's macOS wheel needs libomp, normally from Homebrew. This Mac has no
# Homebrew, but scikit-learn ships libomp inside the venv, so point LightGBM at
# it. Only .venv changes. Run again after reinstalling lightgbm.
set -e
LIB=.venv/lib/python3.13/site-packages/lightgbm/lib/lib_lightgbm.dylib
install_name_tool -add_rpath "@loader_path/../../sklearn/.dylibs" "$LIB"
# Editing a binary voids its signature, and Apple Silicon refuses unsigned code.
codesign --force --sign - "$LIB"
