"""
setup_debug.py
==============
Debug build of the pricing_kernel C++ extension.

Compiles with debug symbols (/Zi) and no optimisation (/Od) so you can:
  - Set breakpoints in curve_engine.h and swap_pricer.h
  - Step through C++ line by line from VS Code
  - Inspect variable values at each node of the bootstrap loop

Usage:
    cd shared/cpp_kernel
    python setup_debug.py build_ext --inplace

After building, copy the resulting .pyd next to the release one so Python
picks it up, OR temporarily rename it to pricing_kernel.pyd.
"""

import pybind11
from setuptools import setup, Extension

ext_modules = [
    Extension(
        "pricing_kernel",
        ["bindings/pybind_module.cpp"],
        include_dirs=["include", pybind11.get_include()],
        language="c++",
        extra_compile_args=[
            "/Zi",       # generate debug symbols (.pdb file)
            "/Od",       # disable optimisation (so stepping works line by line)
            "/std:c++17",
            "/EHsc",
            "/MD",       # use release runtime (matches Python314 release build)
        ],
        extra_link_args=[
            "/DEBUG",    # embed debug info in the .pyd
        ],
    ),
]

setup(
    name="pricing_kernel_debug",
    version="1.0.0",
    description="Debug build of C++ pricing kernel",
    ext_modules=ext_modules,
)
