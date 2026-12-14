"""Run every classification analysis in order"""

import subprocess
import sys
import time

scripts = [
    "explore_data.py",
    "compare_models.py",
    "diagnostics.py",       # reads results/tables/best_params.json written by compare_models.py
    "select_channels.py",
]

if __name__ == "__main__":
    for script in scripts:
        start = time.time()
        print(f"\n===== {script}")
        subprocess.run([sys.executable, script], check=True)
        print(f"===== {script} finished in {time.time() - start:.0f} s")
