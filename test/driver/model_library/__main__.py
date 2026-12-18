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
"""python -m model_library --out DIR [--only NAME ...]  (run from test/driver)"""
import argparse
import sys

from . import get, materialize, names


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m model_library",
        description="Write the test models of the migraphx-driver e2e suite.")
    parser.add_argument("--out", required=True, help="Output folder")
    parser.add_argument("--only",
                        nargs="+",
                        choices=names(),
                        help="Write only these models")
    parser.add_argument("--list",
                        action="store_true",
                        help="List the recipes and exit")
    args = parser.parse_args(argv)
    if args.list:
        for name in names():
            print(f"{name}: {get(name).description}")
        return 0
    out = materialize(args.out, args.only)
    for name in args.only or names():
        files = ", ".join(get(name).files)
        print(f"{out / name}: {files}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
