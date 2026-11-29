"""Run every docs script (regenerating figures and outputs), then zensical.

    python tools/build_docs.py          # build into site/
    python tools/build_docs.py serve    # live preview
"""
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).parents[1]
scripts = root / "docs" / "scripts"
env = {**os.environ, "DOCS_OUT": str(root / "docs" / "assets" / "generated"), "MPLBACKEND": "Agg"}
# side by side: each script writes its own temporary data and its own outputs
running = {script.name: subprocess.Popen([sys.executable, script.name], cwd=scripts, env=env, stdout=subprocess.DEVNULL)
           for script in sorted(scripts.glob("[!_]*.py"))}
failed = [name for name, proc in running.items() if proc.wait() != 0]
if failed:
    sys.exit(f"docs scripts failed: {', '.join(failed)}")
zensical = Path(sys.executable).with_name("zensical")
subprocess.run([str(zensical), *(sys.argv[1:] or ["build"])], cwd=root, check=True)
