"""Minimal runner for project's plain assert functions. No pytest dependency."""
import importlib
import inspect

if __name__ == '__main__':
    count = 0
    for name in ("test_research", "test_walkforward"):
        module = importlib.import_module(name)
        for key, fn in inspect.getmembers(module, inspect.isfunction):
            if key.startswith("test_"):
                fn()
                print("PASS", key, flush=True)
                count += 1
    print(count, "passed")
