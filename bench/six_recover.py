"""Preserve warm fixture measurements logged before AlbumDB became available."""

import json
import re
import sys
from pathlib import Path

from six_meter import OUT

data = {}
for arg in sys.argv[1:]:
    for line in Path(arg).read_text().splitlines():
        m = re.fullmatch(r"([a-z]+-A10-b[0-9]+-o[0-9]+) ([0-9.]+)", line)
        if m:
            data.setdefault(m[1], []).append(float(m[2]))
assert len(data) == 7 and all(len(v) == 5 for v in data.values())
(OUT / "a10.json").write_text(json.dumps(data, indent=2) + "\n")
