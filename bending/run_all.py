"""Run every analysis in order. Pass --skip-cnn to skip the CNN in improvements.py."""

import subprocess
import sys
import time

scripts = [
    "explore_data.py",
    "compare_models.py",
    "diagnostics.py",
    "improvements.py",
    "train_final_model.py",
    "sensor_characterisation.py",
    "physics_linearity.py",
    "signed_model.py",
    "recordings_analysis.py",
    "recordings_models.py",
]

if __name__ == "__main__":
    extra = [a for a in sys.argv[1:] if a == "--skip-cnn"]
    for script in scripts:
        start = time.time()
        print(f"\n===== {script}")
        subprocess.run([sys.executable, script] + (extra if script == "improvements.py" else []), check=True)
        print(f"===== {script} finished in {time.time() - start:.0f} s")
