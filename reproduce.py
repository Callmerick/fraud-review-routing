"""Run from the repository root with Python 3.12."""
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

ROOT = Path(__file__).resolve().parent
EXPECTED = "912d4a2a98136f2eef7e612a2c9bb691f200bf80e5405aad68e3805a8a4efc0d"

def main():
    source = ROOT / "data/raw/creditcard.csv"
    if not source.is_file():
        sys.exit("Missing data/raw/creditcard.csv. See data/README.md.")
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != EXPECTED:
        print("WARNING: different input bytes. Verify the source before interpreting results.")
    env = dict(python=platform.python_version(), system=platform.system(),
               machine=platform.machine(), sha256=digest, same_input_bytes=digest == EXPECTED)
    for name in ("numpy","scipy","scikit-learn","xgboost","xgboost-cpu","pandas","matplotlib","narwhals","joblib","threadpoolctl"):
        try:
            env[name] = version(name)
        except PackageNotFoundError:
            pass
    for script in ("src/common.py","src/make_figures.py"):
        subprocess.run([sys.executable,script], cwd=ROOT, check=True)
    (ROOT/"output/environment.json").write_text(json.dumps(env,indent=2))
    subprocess.run([sys.executable,"compare.py","output"],cwd=ROOT,check=True)

if __name__ == "__main__":
    main()
