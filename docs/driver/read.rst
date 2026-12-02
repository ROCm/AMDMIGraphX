.. option::  <input file>

File to load

.. option::  --test 

Test MIGraphX with single layer GEMM model

.. option::  --onnx

Load as onnx

.. option::  --tf

Load as tensorflow

.. option::  --migraphx

Load as MIGraphX

.. option::  --migraphx-json

Load as MIGraphX JSON

.. option::  --batch [unsigned int] (Default: 1)

For a static model, set batch size. For a dynamic batch model, sets the batch size at runtime.

.. option::  --nhwc

Treat tensorflow format as nhwc

.. option::  --skip-unknown-operators

Skip unknown operators when parsing and continue to parse.

.. option::  --nchw

Treat tensorflow format as nchw

.. option::  --trim, -t [unsigned int]

Trim instructions from the end (Default: 0)

.. option::  --input-dim [std::vector<std::string>]

Dim of a parameter (format: "@name d1 d2 dn")

.. option:: --enable-symbolic

Build ONNX input shapes with symbolic dimensions instead of range-only dynamic dimensions. Model
``dim_param`` names become symbol names. Other ranged or unspecified dimensions are named
``<input>_d<axis>``, while fixed dimensions remain constants.

``--dyn-input-dim`` supplies per-input bounds and optimals and takes precedence over the other
dynamic-dimension options. Otherwise, ``--dim-param`` supplies bounds for a matching model
``dim_param``, and ``--default-dyn-dim`` supplies fallback bounds. A ``name`` field in a
``--dyn-input-dim`` entry creates a symbol with that explicit name even without
``--enable-symbolic``. The static ``--input-dim`` override is not converted to a symbolic shape.

For example::

    migraphx-driver read model.onnx --enable-symbolic --default-dyn-dim "{min:1, max:1024}"

.. option:: --dyn-input-dim [std::vector<std::string>]

Set dynamic dimensions of a parameter using JSON formatting (format "@name" "dynamic_dimension_json")

.. option:: --default-dyn-dim

Set the default dynamic dimension (format {min:x, max:y, optimals:[o1,o2,...]})

.. option::  --optimize, -O

Optimize when reading

.. option::  --apply-pass, -p

Passes to apply to model

.. option::  --graphviz, -g

Print out a graphviz representation.

.. option::  --brief

Make the output brief.

.. option::  --cpp

Print out the program as cpp program.

.. option::  --json

Print out program as json.

.. option::  --netron

Print out program as ONNX protobuf binary viewable in Netron.

.. option::  --text

Print out program in text format.

.. option::  --binary

Print out program in binary format.

.. option::  --py

Print out program using python API.

.. option::  --output, -o [std::string]

Output to file.

.. option::  --external-weights [size] (Default: 128K)

Save literals of at least ``size`` bytes to a separate weights file instead of inside the program
file. ``size`` accepts ``K``, ``M`` and ``G`` suffixes (powers of 1024). Each literal starts at an
offset aligned to 64 bytes and is recorded with its offset, size and MD5 checksum. This requires
``--binary`` or ``--json`` output to a file with ``--output``.

Without ``size``, follow the flag with another flag or put it last, since a value right after it
is taken as the size; a value that names an existing file is rejected with a hint instead of being
misread as a size. For example::

    migraphx-driver compile model.onnx --gpu --binary -o model.mxr --external-weights 1M
    migraphx-driver compile --external-weights --gpu --binary -o model.mxr model.onnx

.. option::  --external-weights-file [std::string] (Default: <output>.data)

Base name of the weights file used by ``--external-weights``. Each save writes a new file beside
it named ``<stem>.<id><extension>``, where ``<id>`` is 16 hexadecimal digits; for example
``model.mxr.data`` becomes ``model.mxr.0123456789abcdef.data``. The weights file is written
before the program file, so a failed save leaves the previous program and its weights intact, and
a program that is still loaded keeps reading its own file. After the new program is in place, the
weights files that the replaced program referenced are deleted unless the new program still
references them or a loaded program maps them. Weights files shared with another program file
that is saved separately are not tracked, so keep such programs in different directories or
save them with ``--reuse-external-data``.

References to the weights file are stored relative to the program file's directory when it is
inside that directory, so the two files can be moved together. Otherwise the reference is
absolute, a warning is printed, and loading the program needs ``--external-data-allow``.

.. option::  --reuse-external-data

When saving, store a reference to the weights file each literal of a loaded MIGraphX program was
read from instead of its data, so the program file points at the original weights file. Weights
that compilation changes, such as by a layout change or quantization, are saved inline, or to the
weights file when ``--external-weights`` is also given.

``recompile`` turns this option and ``--external-weights`` on when the program it reads has
external weights and the output is a binary or JSON file. The recompiled program then references
the weights files of the program it was recompiled from instead of storing the weights inline, and
other weights of at least the ``--external-weights`` size (default 128K) go to a new weights file
beside the output. Deleting the input's weights files breaks the recompiled program, and an output
in another directory needs ``--external-data-allow`` to load. For example::

    migraphx-driver recompile model.mxr --gpu -o recompiled.mxr

Set ``MIGRAPHX_RECOMPILE_INLINE_MXR=1`` to save the weights as the given options say instead: inline
without options, to a new weights file with ``--external-weights``, or as references with
``--reuse-external-data``.

.. option::  --verify-external-weights

When loading a MIGraphX program, check the MD5 checksum of each externally stored literal and fail
on a mismatch or on a literal saved without a checksum. Without it only the offsets and sizes are
checked against the file size. MD5 detects accidental corruption, such as a truncated or replaced
weights file; it is not a defense against a deliberately crafted file.

.. option::  --external-data-allow [std::string]

When loading a MIGraphX program, also accept external data files under this directory. Loading
resolves symbolic links and rejects any external data file whose real location is outside the
program file's directory, so a program cannot read arbitrary files through ``..`` or an absolute
reference. Repeat the option to allow several directories. For example::

    migraphx-driver perf out/model.mxr --external-data-allow /models/onnx

