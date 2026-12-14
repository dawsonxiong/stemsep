"""Keep only the sixth pass's app charges from the hourly export."""

import json
import subprocess
from decimal import Decimal

from six_meter import OUT

rows = json.loads(
    subprocess.check_output(
        [
            "modal",
            "billing",
            "report",
            "--start",
            "2026-12-13",
            "--end",
            "2026-12-14",
            "-r",
            "h",
            "--json",
        ]
    )
)
charges = [
    {k: r[k] for k in ("description", "interval_start", "cost")}
    for r in rows
    if r["interval_start"].startswith("2026-12-13T")
    and r["interval_start"][11:13] >= "05"
    and (
        r["description"].startswith("stemsep-six-")
        or r["description"]
        in (
            "stem-demucs-audit-671dee",
            "stem-demucs-audit-e61a73",
            "stemsep-album-staging",
            "stemsep-tickets-staging",
        )
    )
]
assert charges
total = sum(Decimal(r["cost"]) for r in charges)
print(total)
(OUT / "billing.json").write_text(
    json.dumps({"posted_usd": str(total), "charges": charges}, indent=2) + "\n"
)
