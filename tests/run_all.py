"""Run every test without needing pytest:   python tests/run_all.py"""
import importlib, os, sys, traceback
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here); sys.path.insert(0, os.path.join(here, ".."))
failed = 0
for f in sorted(os.listdir(here)):
    if f.startswith("test_") and f.endswith(".py"):
        mod = importlib.import_module(f[:-3])
        for name in dir(mod):
            if name.startswith("test_"):
                try:
                    getattr(mod, name)(); print(f"ok    {f}::{name}")
                except Exception:
                    failed += 1; print(f"FAIL  {f}::{name}"); traceback.print_exc()
print("\nALL PASSED" if not failed else f"\n{failed} FAILED")
sys.exit(1 if failed else 0)
