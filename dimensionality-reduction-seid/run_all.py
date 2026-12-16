"""Run every script in order and keep the console output in results/logs/."""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "results", "logs")
os.makedirs(LOGS, exist_ok=True)
SCRIPTS = ["3_feature_selection.py", "4A_pca.py", "4B_lda.py", "4C_tsne.py",
           "4D_umap.py", "4E_autoencoder.py", "4F_ica.py"]

if os.path.exists(os.path.join(HERE, "results", "results.json")):
    os.remove(os.path.join(HERE, "results", "results.json"))     # start from a clean file

for s in SCRIPTS:
    t0 = time.time()
    print(f">>> running {s} ...", flush=True)
    p = subprocess.run([sys.executable, os.path.join(HERE, s)], capture_output=True, text=True, cwd=HERE)
    with open(os.path.join(LOGS, s.replace(".py", ".txt")), "w", encoding="utf-8") as f:
        f.write(p.stdout + p.stderr)
    status = "ok" if p.returncode == 0 else f"FAILED (code {p.returncode})"
    print(f"    {status} in {time.time() - t0:.0f}s")
    if p.returncode:
        print(p.stderr)
        sys.exit(p.returncode)
print("\nAll done. Figures and results.json are in the results/ folder.")
