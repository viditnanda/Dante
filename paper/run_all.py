"""Run every verification script; exit nonzero if any fails."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
SCRIPTS = ["verify_counts.py", "verify_ownership.py", "verify_patterns.py", "verify_scalar_rank.py", "verify_grid.py",
           "verify_exact_middle.py", "verify_ars_shuffle.py"]

failed = []
for s in SCRIPTS:
    print(f"\n######## {s}", flush=True)
    args = [sys.executable, str(HERE / s)] + (["--quick"] if "--quick" in sys.argv and s == "verify_scalar_rank.py" else [])
    if subprocess.run(args, cwd=HERE).returncode:
        failed.append(s)
print("\nALL PASSED" if not failed else f"\nFAILED: {failed}")
sys.exit(bool(failed))
