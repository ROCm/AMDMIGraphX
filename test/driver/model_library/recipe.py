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
"""ModelSpec, the @recipe registry, and the shared ONNX and numpy builders."""
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
import onnx
from onnx import helper, numpy_helper

# Suffix of the ONNX external data files the recipes write
ONNX_DATA_SUFFIX = ".weight"
MANIFEST_NAME = "manifest.json"

# Oldest IR version that supports each opset the recipes use
_IR_VERSION_FOR_OPSET = {11: 6, 13: 7}

_NP_TO_ONNX = {"float32": onnx.TensorProto.FLOAT}


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: Tuple[int, ...]
    dtype: str = "float32"

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64)) * np.dtype(
            self.dtype).itemsize

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype
        }


@dataclass
class ModelSpec:
    """A small ONNX model, its weights, and a numpy reference for its outputs."""
    name: str
    description: str
    inputs: Sequence[TensorSpec]
    outputs: Sequence[TensorSpec]
    initializers: Dict[str, np.ndarray]
    nodes: Sequence[onnx.NodeProto]
    reference: Callable[[Dict[str, np.ndarray]], List[np.ndarray]]
    opset: int = 13
    # Initializers stored in the ONNX external data file instead of the model
    external: FrozenSet[str] = frozenset()
    tags: FrozenSet[str] = frozenset()

    @property
    def onnx_file(self) -> str:
        return f"{self.name}.onnx"

    @property
    def weight_file(self) -> Optional[str]:
        return f"{self.name}{ONNX_DATA_SUFFIX}" if self.external else None

    @property
    def files(self) -> List[str]:
        """Every file materialize() writes for this model."""
        names = [self.onnx_file, MANIFEST_NAME]
        if self.weight_file:
            names.append(self.weight_file)
        return names

    def make_inputs(self, seed: int = 0) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        return {
            t.name: rng.uniform(-1.0, 1.0, t.shape).astype(t.dtype)
            for t in self.inputs
        }


_REGISTRY: Dict[str, Callable[[], ModelSpec]] = {}


def recipe(builder: Callable[[], ModelSpec]) -> Callable[[], ModelSpec]:
    """Register a builder; the model is named after the function."""
    name = builder.__name__
    if name in _REGISTRY:
        raise ValueError(f"recipe {name} is registered twice")
    _REGISTRY[name] = builder
    return builder


def registered_names() -> List[str]:
    return sorted(_REGISTRY)


def build(name: str) -> ModelSpec:
    if name not in _REGISTRY:
        raise KeyError(
            f"unknown model recipe {name!r}; known: {', '.join(registered_names())}")
    spec = _REGISTRY[name]()
    if spec.name != name:
        raise ValueError(f"recipe {name} builds a model named {spec.name}")
    unknown = set(spec.external) - set(spec.initializers)
    if unknown:
        raise ValueError(
            f"recipe {name} stores unknown initializers externally: {sorted(unknown)}"
        )
    return spec


def random_array(shape: Sequence[int], seed: int) -> np.ndarray:
    """Seeded float32 weights; every initializer of a recipe uses its own seed."""
    return np.random.default_rng(seed).uniform(-1.0, 1.0,
                                               tuple(shape)).astype(np.float32)


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def array_md5(array: np.ndarray) -> str:
    return md5_bytes(np.ascontiguousarray(array).tobytes())


def make_graph_model(spec: ModelSpec) -> onnx.ModelProto:
    """The ONNX model with every initializer embedded as raw data."""

    def value_info(t: TensorSpec):
        return helper.make_tensor_value_info(t.name, _NP_TO_ONNX[t.dtype],
                                             list(t.shape))

    graph = helper.make_graph(
        list(spec.nodes),
        spec.name,
        [value_info(t) for t in spec.inputs],
        [value_info(t) for t in spec.outputs],
        initializer=[
            numpy_helper.from_array(np.ascontiguousarray(a), name)
            for name, a in spec.initializers.items()
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="migx-driver-tests",
        opset_imports=[helper.make_opsetid("", spec.opset)])
    model.ir_version = _IR_VERSION_FOR_OPSET[spec.opset]
    return model


def save_model(spec: ModelSpec, out_dir: Path) -> Dict[str, dict]:
    """Write the model, moving spec.external into the ONNX external data file.

    The external data is written by hand rather than by onnx.save_model, so its layout
    (consecutive, starting at offset 0) and the location/offset/length entry order that the
    MIGraphX parser reads are fixed. Returns the offset and length of each external tensor.
    """
    out_dir = Path(out_dir)
    model = make_graph_model(spec)
    layout = {}
    if spec.external:
        with open(out_dir / spec.weight_file, "wb") as f:
            for tensor in model.graph.initializer:
                if tensor.name not in spec.external:
                    continue
                data = tensor.raw_data
                offset = f.tell()
                f.write(data)
                tensor.ClearField("raw_data")
                tensor.data_location = onnx.TensorProto.EXTERNAL
                for key, value in (("location", spec.weight_file),
                                   ("offset", str(offset)), ("length",
                                                             str(len(data)))):
                    entry = tensor.external_data.add()
                    entry.key = key
                    entry.value = value
                layout[tensor.name] = {"offset": offset, "length": len(data)}
    onnx_path = out_dir / spec.onnx_file
    onnx.save_model(model, str(onnx_path))
    onnx.checker.check_model(str(onnx_path))
    return layout


def write_manifest(spec: ModelSpec, out_dir: Path,
                   layout: Dict[str, dict]) -> dict:
    manifest = {
        "name":
        spec.name,
        "description":
        spec.description,
        "onnx":
        spec.onnx_file,
        "weight":
        spec.weight_file,
        "opset":
        spec.opset,
        "tags":
        sorted(spec.tags),
        "inputs": [t.to_json() for t in spec.inputs],
        "outputs": [t.to_json() for t in spec.outputs],
        "initializers": [{
            "name": name,
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "nbytes": int(a.nbytes),
            "md5": array_md5(a),
            "external": name in spec.external,
            **layout.get(name, {}),
        } for name, a in spec.initializers.items()],
    }
    (Path(out_dir) / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2),
                                               encoding="utf-8")
    return manifest


@dataclass
class CaseModel:
    """A recipe's files copied into a test's case folder."""
    spec: ModelSpec
    onnx: Path
    weight: Optional[Path]
    manifest: dict
    files: List[Path] = field(default_factory=list)

    @property
    def file_names(self) -> set:
        return {f.name for f in self.files}

    def initializer(self, name: str) -> dict:
        for entry in self.manifest["initializers"]:
            if entry["name"] == name:
                return entry
        raise KeyError(f"{self.spec.name} has no initializer {name}")
