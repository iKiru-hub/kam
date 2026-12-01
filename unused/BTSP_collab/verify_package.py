from pathlib import Path
import hashlib, json, os
root = Path(__file__).resolve().parent
manifest = json.loads((root / "MANIFEST.json").read_text())
failures = []
for item in manifest["files"]:
    p = root / item["path"]
    if item["type"] == "symlink":
        if not p.is_symlink() or os.readlink(p) != item["target"] or not p.exists():
            failures.append(item["path"])
        continue
    if not p.is_file() or p.stat().st_size != item["bytes"]:
        failures.append(item["path"]); continue
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    if h.hexdigest() != item["sha256"]:
        failures.append(item["path"])
if failures:
    raise SystemExit("Verification failed: " + ", ".join(failures))
print(f"Verified {len(manifest['files'])} files and links.")
