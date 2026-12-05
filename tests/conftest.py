"""Make the `scripts/` directory importable from tests.

`scripts/` is not a package (its files are CLI entry points, not library code), so
`pytest.ini`'s `pythonpath = src` does not cover it. Rather than adding an `__init__.py`
and blurring that distinction, this conftest registers a tiny shim module named
`scripts_import` whose attributes are the loaded script modules.
"""

import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

_shim = types.ModuleType("scripts_import")
for path in sorted(SCRIPTS.glob("*.py")):
    spec = importlib.util.spec_from_file_location(f"_script_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:  # noqa: BLE001 - a script needing optional deps must not break tests
        continue
    setattr(_shim, path.stem, module)
sys.modules["scripts_import"] = _shim
