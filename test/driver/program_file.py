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
"""Read a saved MIGraphX program (msgpack .mxr or JSON) without the migraphx module.

The layout follows program::to_value (src/program.cpp): {version, migraphx_version, targets,
contexts, modules: {name: {name, nodes: [{output, name, shape, normalized, operator, inputs,
literal?}]}}}. Literal data is {shape, data} inline or {shape, external: {file_path, offset,
size, checksum}} (src/serialize.cpp). An @literal node keeps it under "literal"; a lowered
gpu::literal keeps it in its operator under "data".
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import msgpack

# Element sizes of shape::type_string() names
_TYPE_SIZES = {
    "bool_type": 1,
    "half_type": 2,
    "bf16_type": 2,
    "float_type": 4,
    "double_type": 8,
    "uint8_type": 1,
    "int8_type": 1,
    "uint16_type": 2,
    "int16_type": 2,
    "int32_type": 4,
    "int64_type": 8,
    "uint32_type": 4,
    "uint64_type": 8,
    "fp8e4m3fnuz_type": 1,
    "fp8e4m3fn_type": 1,
    "fp8e5m2_type": 1,
    "fp8e5m2fnuz_type": 1,
    "fp4x2_type": 1,
}


def _normalize(v: Any) -> Any:
    """Turn the binary encodings of both formats into bytes."""
    if isinstance(v, dict):
        # JSON stores binary data as {"bytes": [...]} (src/json.cpp)
        if len(v) == 1 and "bytes" in v and isinstance(v["bytes"], list):
            return bytes(v["bytes"])
        return {k: _normalize(x) for k, x in v.items()}
    if isinstance(v, list):
        # msgpack stores binary data as an array of bin chunks (src/msgpack.cpp)
        if v and all(isinstance(x, bytes) for x in v):
            return b"".join(v)
        return [_normalize(x) for x in v]
    return v


def shape_bytes(shape: Dict[str, Any]) -> Optional[int]:
    """Bytes a standard or strided shape spans, like shape::bytes(); None if unknown."""
    size = _TYPE_SIZES.get(shape.get("type"))
    lens = shape.get("lens") or []
    strides = shape.get("strides") or []
    if size is None or shape.get("sub_shapes") or len(lens) != len(strides):
        return None
    if any(n == 0 for n in lens):
        return 0
    return size * (sum((n - 1) * s for n, s in zip(lens, strides)) + 1)


@dataclass(frozen=True)
class ExternalRef:
    file_path: str
    offset: int
    size: int
    checksum: str

    @classmethod
    def from_value(cls, v: Dict[str, Any]) -> "ExternalRef":
        return cls(str(v["file_path"]), int(v["offset"]), int(v["size"]),
                   str(v.get("checksum", "")).lower())

    @property
    def is_absolute(self) -> bool:
        return Path(self.file_path).is_absolute()

    def resolve(self, program_path: Path) -> Path:
        """Relative references resolve against the program file's folder."""
        p = Path(self.file_path)
        return p if p.is_absolute() else Path(program_path).parent / p

    def key(self) -> tuple:
        return (self.file_path, self.offset, self.size, self.checksum)


@dataclass(frozen=True)
class Literal:
    module: str
    output: str
    op: str
    shape: Dict[str, Any]
    data: Optional[bytes]
    external: Optional[ExternalRef]

    @property
    def is_external(self) -> bool:
        return self.external is not None

    @property
    def nbytes(self) -> int:
        if self.external is not None:
            return self.external.size
        return len(self.data or b"")

    @property
    def md5(self) -> str:
        """The external checksum, or the md5 of the inline bytes."""
        if self.external is not None:
            return self.external.checksum
        return hashlib.md5(self.data or b"").hexdigest()


def _raw_data_values(v: Any) -> Iterator[Dict[str, Any]]:
    """Every literal value ({shape, data|external}) nested in an operator value."""
    if isinstance(v, dict):
        if "shape" in v and (isinstance(v.get("data"), bytes)
                             or isinstance(v.get("external"), dict)):
            yield v
            return
        for x in v.values():
            yield from _raw_data_values(x)
    elif isinstance(v, list):
        for x in v:
            yield from _raw_data_values(x)


class ProgramFile:
    """A saved program parsed into plain Python values."""

    def __init__(self, path: Path, fmt: str, value: Dict[str, Any]):
        self.path = Path(path)
        self.format = fmt
        self.value = value

    @classmethod
    def load(cls, path) -> "ProgramFile":
        path = Path(path)
        raw = path.read_bytes()
        if raw.lstrip()[:1] == b"{":
            return cls(path, "json", _normalize(json.loads(raw.decode("utf-8"))))
        value = msgpack.unpackb(raw, raw=False, strict_map_key=False)
        return cls(path, "msgpack", _normalize(value))

    @property
    def version(self) -> int:
        return int(self.value["version"])

    @property
    def migraphx_version(self) -> str:
        return str(self.value.get("migraphx_version", ""))

    @property
    def target_names(self) -> List[str]:
        return [t["name"] for t in self.value.get("targets") or []]

    @property
    def is_compiled(self) -> bool:
        return bool(self.target_names)

    def modules(self) -> Dict[str, Dict[str, Any]]:
        return self.value.get("modules") or {}

    def nodes(self, module: Optional[str] = None) -> Iterator[tuple]:
        """(module name, node) pairs, of one module or of all."""
        for name, mod in self.modules().items():
            if module is not None and name != module:
                continue
            for node in mod.get("nodes") or []:
                yield name, node

    def literals(self) -> List[Literal]:
        result = []
        for mod, node in self.nodes():
            if node["name"] == "@literal":
                raws = [node.get("literal") or {}]
            else:
                raws = list(_raw_data_values(node.get("operator")))
            for raw in raws:
                ext = raw.get("external")
                result.append(
                    Literal(module=mod,
                            output=str(node.get("output", "")),
                            op=node["name"],
                            shape=raw.get("shape") or {},
                            data=raw.get("data") if ext is None else None,
                            external=ExternalRef.from_value(ext)
                            if isinstance(ext, dict) else None))
        return result

    def external_refs(self) -> List[ExternalRef]:
        return [l.external for l in self.literals() if l.external is not None]

    def inline_literals(self) -> List[Literal]:
        return [l for l in self.literals() if l.external is None]

    def comment(self, tag: str) -> Optional[str]:
        """Text of the @comment with this tag in the main module, or None."""
        for _, node in self.nodes("main"):
            op = node.get("operator") or {}
            if node["name"] == "@comment" and op.get("tag") == tag:
                return op.get("text")
        return None

    def _json_comment(self, tag: str) -> Optional[Dict[str, Any]]:
        text = self.comment(tag)
        return None if text is None else json.loads(text)

    def gpu_target(self) -> Optional[Dict[str, Any]]:
        """Device description recorded by --recompilable (gpu_target comment)."""
        return self._json_comment("gpu_target")

    def gpu_arch(self) -> Optional[str]:
        target = self.gpu_target()
        return None if target is None else target.get("arch")

    def compile_options(self) -> Optional[Dict[str, Any]]:
        """Compile options recorded by --recompilable (gpu_compile_options comment)."""
        return self._json_comment("gpu_compile_options")
