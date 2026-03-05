"""
Build script for the pricing_kernel C++ extension module.

Uses pybind11 setup tools with platform-specific compile flags:
  - Windows (MSVC): /O2, /std:c++17, /EHsc
  - Unix (GCC/Clang): -O3, -std=c++17

Usage:
    pip install .
    # or
    python setup.py build_ext --inplace
"""

import platform
import pybind11
from setuptools import setup, Extension

ext_modules = [
    Extension(
        "pricing_kernel",
        ["bindings/pybind_module.cpp"],
        include_dirs=["include", pybind11.get_include()],
        language="c++",
    ),
]

# Platform-specific compile flags
if platform.system() == "Windows":
    for ext in ext_modules:
        ext.extra_compile_args = ["/O2", "/std:c++17", "/EHsc"]
else:
    for ext in ext_modules:
        ext.extra_compile_args = ["-O3", "-std=c++17"]

setup(
    name="pricing_kernel",
    version="1.0.0",
    description="C++ pricing kernel for rates curve and swap pricing",
    ext_modules=ext_modules,
)
