"""
debug_attach.py
===============
Run this script, then attach Visual Studio to this python.exe process.

Steps:
1. Run:  python debug_attach.py
2. Open Visual Studio
3. Debug → Attach to Process → find python.exe → Attach
4. Set breakpoints in curve_engine.h
5. Press Enter here to continue execution into the C++ code
"""

import sys
sys.path.insert(0, ".")
# Force Python to load the LOCAL debug .pyd, not the pip-installed one
sys.path.insert(0, r"c:\Users\amand\OneDrive\Quant 300\Projects 12 Feb\Project 1 quoter\shared\cpp_kernel")

import pricing_kernel as _ck
print(f"pricing_kernel loaded from: {_ck.__file__}")
print(f"Python PID: {__import__('os').getpid()}")
print(">>> Attach Visual Studio now, then press Enter to continue...")
input()

# ── This is where the C++ code gets called ───────────────────────────────────
from module_a_curves.data_loader import RatesDataLoader
from module_a_curves.curve_bootstrapper import CurveBootstrapper

loader = RatesDataLoader()
instruments = loader.get_instruments_for_date()

bootstrapper = CurveBootstrapper()

print(">>> About to call bootstrap_curve in C++ — breakpoint should hit now...")
curve = bootstrapper.bootstrap(instruments)   # <-- C++ breakpoint hits here

print(f"Curve built: {curve}")
print(f"df(1Y)  = {curve.df(1.0):.6f}")
print(f"df(5Y)  = {curve.df(5.0):.6f}")
print(f"df(10Y) = {curve.df(10.0):.6f}")
