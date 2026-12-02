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
"""Read the golden inputs and outputs stored beside a zoo model.

load_cases() is the entry point. The golden data, by default in the folder of
the model, holds one test case per test_data_set_*/ folder, in one of these
formats:

    cat.csv       a tab-separated row per tensor: INPUT or OUTPUT, the tensor
                  name, a data file name and the ONNX type. The tensor is read
                  from <data file>.mgx (migraphx::save_argument).
    *.pb          input_<i>.pb and output_<i>.pb TensorProto files.

A test set whose golden data is missing or cannot be read is skipped.
Older archives hold test_data_*.npz files instead of folders. To support
another format add a reader beside read_cat_case() and select it in
read_case().
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
import test_runner as tr  # noqa: E402
import migraphx  # noqa: E402


class GoldenDataError(Exception):
    """A test set lacks an input or a golden output, or is malformed."""


def read_cat_case(folder, params, outs):
    files = {'INPUT': {}, 'OUTPUT': {}}
    with open(os.path.join(folder, 'cat.csv')) as cat:
        for line in cat.read().splitlines():
            if not line.strip():
                continue
            fields = line.split('\t')
            if len(fields) < 3 or fields[0] not in files:
                raise GoldenDataError("bad cat.csv row: {!r}".format(line))
            kind, name, data_file = fields[:3]
            files[kind][name] = data_file + '.mgx'

    missing = [name for name in params if name not in files['INPUT']]
    missing += [name for name in outs if name not in files['OUTPUT']]
    if missing:
        raise GoldenDataError("cat.csv has no row for: {}".format(
            ', '.join(missing)))
    needed = [files['INPUT'][name] for name in params]
    needed += [files['OUTPUT'][name] for name in outs]
    absent = [f for f in needed if not os.path.isfile(os.path.join(folder, f))]
    if absent:
        raise GoldenDataError("no {}".format(', '.join(absent)))

    def load(data_file):
        return np.array(migraphx.argument.load(os.path.join(folder,
                                                            data_file)))

    return ({name: load(files['INPUT'][name])
             for name in params},
            [load(files['OUTPUT'][name]) for name in outs])


def read_pb_case(folder, params, outs):
    needed = ['input_{}.pb'.format(i) for i in range(len(params))]
    needed += ['output_{}.pb'.format(i) for i in range(len(outs))]
    absent = [f for f in needed if not os.path.isfile(os.path.join(folder, f))]
    if len(absent) == len(needed):
        raise GoldenDataError("no cat.csv or .pb files")
    if absent:
        raise GoldenDataError("no {}".format(', '.join(absent)))

    return tr.wrapup_inputs(folder, params), tr.read_outputs(folder, outs)


def read_npz_case(path, params):
    inputs, gold = tr.load_npz_case(path)
    return tr.map_inputs(params, inputs), gold


def find_models(folder):
    """Paths of the .onnx models in folder, in sorted order."""
    return [
        os.path.join(folder, name) for name in sorted(os.listdir(folder))
        if name.endswith('.onnx') and not name.startswith('._')
        and os.path.isfile(os.path.join(folder, name))
    ]


def find_model(folder):
    """Path of the first .onnx model in folder, or None when it has none."""
    models = find_models(folder)
    return models[0] if models else None


def reason(error):
    if isinstance(error, GoldenDataError):
        return str(error)
    return "cannot read it: {}: {}".format(
        type(error).__name__,
        str(error).splitlines()[0] if str(error) else '')


def read_case(folder, params, outs):
    """({input name: array}, [golden outputs in model output order]) of one
    test_data_set_*/ folder."""
    if os.path.isfile(os.path.join(folder, 'cat.csv')):
        return read_cat_case(folder, params, outs)
    return read_pb_case(folder, params, outs)


def load_cases(folder, params=None, outs=None, skipped=None, model_path=None):
    """(input_shapes, [(label, inputs, gold)]) from the golden data in folder,
    or (None, []) when it has none. params and outs are the model's input and
    output names; when omitted they are read from model_path, by default the
    first model in folder.
    A test set whose golden data is missing or cannot be read is left out;
    when skipped is a list, (label, reason) is appended to it for each one."""
    if params is None or outs is None:
        model_path = model_path or find_model(folder)
        if model_path is None:
            raise ValueError("No .onnx model found in {}".format(folder))
        if params is None:
            params = tr.model_parameter_names(model_path)
        if outs is None:
            outs = tr.model_output_names(model_path)

    cases = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not name.startswith('test_data_set_') or not os.path.isdir(path):
            continue
        try:
            cases.append((name, ) + read_case(path, params, outs))
        except Exception as e:
            if skipped is not None:
                skipped.append((name, reason(e)))
    if not cases:
        for i, path in enumerate(
                sorted(glob.glob(os.path.join(folder, 'test_data_*.npz')))):
            label = 'test_data_{}'.format(i)
            try:
                cases.append((label, ) + read_npz_case(path, params))
            except Exception as e:
                if skipped is not None:
                    skipped.append((label, reason(e)))
    if not cases:
        return None, []

    return {name: data.shape for name, data in cases[0][1].items()}, cases


def read_dim_params(model_path):
    """{name: size} from the dim_params of <model>.onnx.json, which bind the
    model's symbolic dimensions. Empty when the file is absent."""
    path = model_path + '.json'
    if not os.path.isfile(path):
        return {}
    with open(path) as config:
        dim_params = json.load(config).get('dim_params', {})

    return {name: int(size) for name, size in dim_params.items()}
