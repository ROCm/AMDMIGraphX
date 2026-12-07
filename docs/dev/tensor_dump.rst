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
   * - ``--tensor-dump-inputs``
     - Also dump the inputs of every dumped instruction (``stage`` ``input``), see below.
   * - ``--tensor-dump-constant-inputs``
     - With ``--tensor-dump-inputs``, also dump inputs that are constants (usually weights).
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
    sink.attach(env); // sets env.trace, and with dump_inputs env.select_inputs and env.trace_inputs
    sink.begin_execution();
    prog.eval(params, env);

The program must not change between the construction of the sink and the last evaluation that
uses it. Call ``begin_execution`` before each evaluation so the rows of the runs can be told apart.

What is dumped
--------------

The output (and with ``dump_inputs`` the inputs) of every instruction that is the result of a kernel or an operator: builtins
(``@param``, ``@literal``, ``@return``, ...) and allocations are not dumped. A tuple result is
written as one tensor per component, with ``index`` 0, 1, ...

Inputs
^^^^^^

With ``tensor_dump_options::dump_inputs`` (``--tensor-dump-inputs``) the inputs of every dumped
instruction are written too, as a snapshot **right before the instruction runs**
(``stage`` ``input``, ``index`` is the position in ``instruction::inputs``, ``input_source``
``snapshot``). They are written before the outputs of the same instruction, so a call is its
input rows followed by its output rows, as in the HIP-EP dump.

The snapshot is a copy that the program makes only for instructions that the dump selects
(``execution_environment::select_inputs``, ``execution_environment::trace_inputs``); a run
without them copies nothing. The copy is the value the instruction reads, so a kernel that
changes its input in place cannot hide it. These inputs are skipped, because they hold no
usable value before the instruction runs or are not a tensor:

* allocations, scratch memory (``load``), and the output parameters of the program,
* the argument that a code object writes its result to (``output_arg``),
* tuples (their components are the outputs of the instruction that made them),
* constants (``@literal``, usually weights), unless ``include_constant_inputs`` is set.

An input is named after the instruction that produced it, with the same provenance rules as
an output, so an input that a rewrite changed (for example a layout copy) is only
``node_origin_only``, and the original value appears as the input of the instruction that made the
copy.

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
     - ``output``, or ``input`` (a snapshot taken before the instruction ran).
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
     - Name of the ONNX value this tensor is, only when it is known exactly (see below). Empty
       otherwise. With several names, the one with the strongest ``provenance``, the first
       recorded on a tie.
   * - ``provenance``
     - How well ``onnx_name`` is known: ``verified_value``, ``identity_propagated``,
       ``transformed``, ``node_origin_only`` or ``unresolved`` (see below).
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
     - Scope of ``onnx_name``: the module that the parser put the value in (``main``, or the
       module of the branch or body of an ``If``/``Loop``). Empty without a name.
   * - ``onnx_node_origins``
     - Comma separated debug symbols of the instruction (see :ref:`debug-symbols`).
   * - ``onnx_output_index``
     - Index of the value among the outputs of its ONNX node (``Split``, ``TopK``, ...). Empty
       without a name.
   * - ``input_source``
     - ``snapshot`` for an input row, empty for an output row.
   * - ``onnx_values``
     - Every exact name the tensor has, as a JSON array of ``scope``, ``name``,
       ``output_index``, ``producer`` and ``status``. A tensor can have several names, for
       example when a rewrite replaced an operator by an existing instruction.

Provenance
^^^^^^^^^^

A name that a compiler attached is a hint, not proof that the values are that ONNX tensor. The
``provenance`` column says what the dump knows. Only ``verified_value`` and ``identity_propagated``
may be used to match a tensor with the ONNX tensor of the same name automatically; the key is
the triple (``graph_scope``, ``onnx_name``, ``onnx_output_index``).

``verified_value``
    The ONNX parser bound ``onnx_name`` to the result of this instruction. It is recorded when
    the model is parsed with ``--debug-symbols`` and nowhere else.

``identity_propagated``
    A rewrite replaced the verified instruction by this one (``module::replace_instruction``), and
    the type and the lengths did not change. The layout may differ, the dump resolves it. The
    value is the named value up to the numerical difference of the rewrite (for example
    reassociation or a lower precision).

``transformed``
    A rewrite carried the name to a result of another type or of other lengths. The values are
    derived from the named value but are **not** that value; do not compare them.

``node_origin_only``
    The instruction has debug symbols (ONNX node names), listed in ``onnx_node_origins``. The
    tensor is **not** the value of a named ONNX tensor, and ``onnx_name`` is empty. Use it to find
    the neighbourhood of a problem, never to match two backends automatically.

``unresolved``
    The instruction has no debug symbols and no name, for example because the model was not parsed
    with ``--debug-symbols``.

What gets a name
^^^^^^^^^^^^^^^^

* The parser names the instruction that it binds to every ``node.output(i)`` of every node
  (``Split``, ``TopK``, ... have one name per output, with ``onnx_output_index``), to every graph
  input and to every initializer. A node that parses into several instructions names only the one
  that is the value of the ONNX output.
* A name follows an instruction when a pass replaces the instruction in place (``replace_instruction``
  with an operator) or by another instruction. When the replacement already has names, it gets the
  others as well.
* A fused kernel gets the name of the instruction that it replaced, which is the last operator
  of the fused chain. The names of the values inside of the chain do not exist after the fusion:
  nothing is dumped for them and nothing claims them.
* A tuple result of a kernel is split into components, and a component takes the names of the
  ``get_tuple_elem`` instructions that read it. A component that nothing reads has no name.
* Names are saved with the instruction in an MXR file.

If a pass does not use ``replace_instruction`` the name is not carried over, and the tensor falls
back to ``node_origin_only``.

Errors
------

An error names the instruction, the tensor index, and the shape. With the default policy the run
fails; with ``warn_and_continue`` the tensor is logged and skipped. The manifest only has a row
for a tensor whose file was written completely.
