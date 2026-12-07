.. meta::
  :description: MIGraphX tensor dump reference
  :keywords: MIGraphX, code base, contribution, developing, tensor dump, accuracy, debugging

.. _tensor-dump:

Tensor Dump
===========

The tensor dump writes the tensors of a running program to a directory, so the values that a
compiled program computes can be compared with the values of another backend, for example the
HIP-EP post-fusion dump or ONNX Runtime. It is off unless it is asked for: a program that runs
without a dump does no file I/O and no extra copy.

The dump is built on the trace callback of ``program::eval``
(``execution_environment::trace``). It does not change how a program is compiled, fused or
launched.

Using the dump
--------------

With the driver
^^^^^^^^^^^^^^^

.. code-block:: bash

    migraphx-driver run model.onnx --gpu --debug-symbols --tensor-dump-dir dump

The directory is created when needed and must not already hold a ``tensors.tsv``, so two runs
cannot be mixed. These options only apply to ``run``:

.. list-table::
   :header-rows: 1

   * - Option
     - Meaning
   * - ``--tensor-dump-dir <dir>``
     - Enable the dump and write it to ``<dir>``.
   * - ``--tensor-dump-filter <regex>``
     - Only dump instructions whose ``kernel_id`` matches the regular expression (ECMAScript, searched).
   * - ``--tensor-dump-exclude <regex>``
     - Skip instructions whose ``kernel_id`` matches the regular expression.
   * - ``--tensor-dump-code-objects-only``
     - Only dump the results of ``gpu::code_object`` instructions.
   * - ``--tensor-dump-warn-on-error``
     - Warn and skip a tensor that cannot be dumped. By default the run fails and names the tensor.
   * - ``--tensor-dump-max-tensor-bytes <n>``
     - A tensor larger than ``n`` bytes is an error (default 1 GiB).
   * - ``--tensor-dump-max-total-bytes <n>``
     - Once the dump holds ``n`` bytes, every further tensor is an error (default 16 GiB).

With the C++ API
^^^^^^^^^^^^^^^^

.. code-block:: cpp

    #include <migraphx/tensor_dump.hpp>

    migraphx::tensor_dump_options options;
    options.directory = "dump";
    migraphx::tensor_dump_sink sink{prog, options};

    migraphx::execution_environment env;
    env.trace = sink.trace_callback();
    sink.begin_execution();
    prog.eval(params, env);

The program must not change between the construction of the sink and the last evaluation that
uses it. Call ``begin_execution`` before each evaluation so the rows of the runs can be told apart.

What is dumped
--------------

The output of every instruction that is the result of a kernel or an operator: builtins
(``@param``, ``@literal``, ``@return``, ...) and allocations are not dumped. A tuple result is
written as one tensor per component, with ``index`` 0, 1, ...

Every tensor file holds the elements in **logical row-major order**: the strides of the source
tensor (a transposed or broadcast view, a slice) are resolved while writing and the elements are
copied bit for bit, nothing is converted. The ``strides`` column keeps the original strides for
information.

Tensors of dynamic shape are not supported. Elements of an empty tensor are an empty file.

Manifest
--------

``tensors.tsv`` is a tab separated file with one row per tensor, appended in execution order. The
first eleven columns are the columns of the HIP-EP post-fusion dump, in the same order and with
the same file naming (``<sequence>_<kind>_<id>_<stage>_<index>.bin``), so the tools that read that
dump read this one. The columns after them are MIGraphX specific.

.. list-table::
   :header-rows: 1

   * - Column
     - Meaning
   * - ``sequence``
     - Number of the snapshot, from 0, in the order of writing.
   * - ``kernel_kind``
     - ``RMT`` for a ``gpu::code_object`` whose symbol was made by rocMLIR (``mlir_`` prefix),
       ``CUSTOM`` for any other code object, ``LIBRARY`` for any other ``gpu::`` or ``hip::``
       instruction, ``OTHER`` for an instruction of another target (for example ``ref``).
   * - ``kernel_id``
     - ``<module>_<instruction index>_<symbol or operator name>``.
   * - ``stage``
     - ``output``.
   * - ``index``
     - Tensor index within the instruction (tuple component).
   * - ``dtype``
     - ``f16``, ``bf16``, ``f32``, ``f64``, ``i8`` to ``i64``, ``u8`` to ``u64``, ``bool``,
       ``f8e4m3fn``, ``f8e4m3fnuz``, ``f8e5m2``, ``f8e5m2fnuz``.
   * - ``dims``
     - Comma separated lengths.
   * - ``bytes``
     - Size of the file.
   * - ``file``
     - File name, relative to the dump directory.
   * - ``onnx_name``
     - Name of the ONNX value this tensor is, only when it is known exactly. Empty otherwise.
   * - ``provenance``
     - Why ``onnx_name`` is what it is, see below.
   * - ``backend``
     - ``migraphx``.
   * - ``execution_id``
     - Number of ``begin_execution`` calls before this run, from 0.
   * - ``invocation_id``
     - How often the instruction ran before in this execution (loops and nested modules).
   * - ``module``
     - Name of the module of the instruction (``main`` or a submodule).
   * - ``instruction_id``
     - Index of the instruction in its module.
   * - ``kernel_name``
     - Code object symbol, or the operator name.
   * - ``strides``
     - Strides of the source tensor in elements.
   * - ``layout``
     - ``logical_row_major``.
   * - ``graph_scope``
     - ONNX graph scope of ``onnx_name`` when it is known.
   * - ``onnx_node_origins``
     - Comma separated debug symbols of the instruction (see :ref:`debug-symbols`).

Provenance
^^^^^^^^^^

A name that a compiler attached is a hint, not proof that the values are that ONNX tensor. The
``provenance`` column says what the dump knows:

``node_origin_only``
    The instruction has debug symbols (ONNX node names), listed in ``onnx_node_origins``. The
    tensor is **not** the value of a named ONNX tensor, and ``onnx_name`` is empty. Use it to find
    the neighbourhood of a problem, never to match two backends automatically.

``unresolved``
    The instruction has no debug symbols, for example because the model was not parsed with
    ``--debug-symbols``.

Errors
------

An error names the instruction, the tensor index, and the shape. With the default policy the run
fails; with ``warn_and_continue`` the tensor is logged and skipped. The manifest only has a row
for a tensor whose file was written completely.
