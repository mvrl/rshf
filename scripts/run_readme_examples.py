"""Run the loading examples in each model README and report which ones work.

Each ```python block under a model README's "### Load" heading runs in its own
subprocess. The examples download real weights, so this needs network access and
is not part of the offline unit tests.

    python scripts/run_readme_examples.py                 # every model
    python scripts/run_readme_examples.py satclip croma   # selected models
"""

import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCK = re.compile(r"^#### (?P<heading>.+?)\n+```python\n(?P<code>.*?)```", re.M | re.S)
# Gated weights (DINOv3) need a Hugging Face login that has accepted the licence.
GATED = ("GatedRepoError", "gated repo", "Access to model", "401 Client Error")


def examples(model_dirs):
    for readme in sorted(model_dirs):
        text = readme.read_text(encoding="utf-8")
        if "\n### Load\n" not in text:
            continue
        section = text.split("\n### Load\n", 1)[1]
        for match in BLOCK.finditer(section):
            yield readme.parent.name, match["heading"], match["code"]


def main(selected):
    readmes = [p for p in (ROOT / "rshf").glob("*/*") if p.name.lower() == "readme.md"]
    if selected:
        readmes = [p for p in readmes if p.parent.name in selected]
    results = []
    for model, heading, code in examples(readmes):
        start = time.time()
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
        output = (proc.stdout + proc.stderr).strip()
        if proc.returncode == 0:
            status = "ok"
        elif any(marker in output for marker in GATED):
            status = "skipped (gated)"
        else:
            status = "FAILED"
        last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        print(f"{status:16} {model}/{heading}  ({time.time() - start:.0f}s)  {last}", flush=True)
        if status == "FAILED":
            print("    " + "\n    ".join(output.splitlines()[-15:]), flush=True)
        results.append(status)
    failed = results.count("FAILED")
    print(f"\n{len(results)} examples: {results.count('ok')} ok, {failed} failed, "
          f"{len(results) - failed - results.count('ok')} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(set(sys.argv[1:])))
