"""Run every verification script; exit nonzero if any fails."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
SCRIPTS = ["verify_counts.py", "verify_ownership.py", "verify_patterns.py", "verify_scalar_rank.py", "verify_grid.py",
           "verify_exact_middle.py", "verify_ars_shuffle.py",
           "verify_effective.py", "verify_ownership_chain.py", "verify_invariants.py"]

failed = []
for s in SCRIPTS:
    print(f"\n######## {s}", flush=True)
    args = [sys.executable, str(HERE / s)]
    if "--quick" in sys.argv:
        args += {"verify_scalar_rank.py": ["--quick"], "verify_effective.py": ["--quick"], "verify_ownership_chain.py": ["3"],
                 "verify_invariants.py": ["--quick"]}.get(s, [])
    if subprocess.run(args, cwd=HERE).returncode:
        failed.append(s)
print("\nALL PASSED" if not failed else f"\nFAILED: {failed}")
sys.exit(bool(failed))
