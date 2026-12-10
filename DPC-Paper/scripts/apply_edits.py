"""Apply exact text replacements: apply_edits.py <file> <edits.json>  (list of [old, new])."""
import json, sys
from pathlib import Path
p = Path(sys.argv[1]); s = p.read_text(encoding="utf-8")
for old, new in json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")):
    if old not in s:
        sys.exit(f"NOT FOUND in {p.name}: {old[:90]}")
    s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("ok", p.name)
