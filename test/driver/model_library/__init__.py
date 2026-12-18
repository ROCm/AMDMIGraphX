#####################################################################################
# The MIT License (MIT)
#
# Copyright (c) 2015-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#####################################################################################
"""Library of small ONNX models built from recipes (one file per model in recipes/)."""
import json
import shutil
from pathlib import Path
from typing import Iterable, List, Optional

from .recipe import (MANIFEST_NAME, ONNX_DATA_SUFFIX, CaseModel, ModelSpec,
                     TensorSpec, array_md5, build, random_array, recipe,
                     registered_names, save_model, write_manifest)
from . import recipes  # noqa: F401  (imports every recipe module, which registers it)

__all__ = [
    "CaseModel", "ModelSpec", "TensorSpec", "MANIFEST_NAME", "ONNX_DATA_SUFFIX",
    "array_md5", "copy_materialized", "get", "materialize", "names",
    "random_array", "recipe"
]


def names() -> List[str]:
    return registered_names()


def get(name: str) -> ModelSpec:
    """A freshly built spec; builders are deterministic, so every call is equal."""
    return build(name)


def materialize(out_dir: Path, only: Optional[Iterable[str]] = None) -> Path:
    """Write <out_dir>/<name>/ with the .onnx, any .weight file, and manifest.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in (list(only) if only else names()):
        spec = get(name)
        model_dir = out_dir / name
        if model_dir.exists():
            shutil.rmtree(model_dir)
        model_dir.mkdir()
        layout = save_model(spec, model_dir)
        write_manifest(spec, model_dir, layout)
    return out_dir


def copy_materialized(library_dir: Path, name: str, dest: Path) -> CaseModel:
    """Copy one materialized model into dest, where each test works on its own copy."""
    src = Path(library_dir) / name
    if not src.is_dir():
        raise FileNotFoundError(
            f"model {name} is not materialized in {library_dir}")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    spec = get(name)
    files = [Path(shutil.copy2(src / f, dest / f)) for f in spec.files]
    manifest = json.loads((dest / MANIFEST_NAME).read_text(encoding="utf-8"))
    return CaseModel(spec=spec,
                     onnx=dest / spec.onnx_file,
                     weight=dest / spec.weight_file if spec.weight_file else None,
                     manifest=manifest,
                     files=files)
