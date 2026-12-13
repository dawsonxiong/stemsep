"""Patch an isolated archive of stemplayer 5f7243e for tickets.py. Never run in a checkout."""

import re
import sys
from pathlib import Path


def patch(root, name, kv, endpoint):
    assert re.fullmatch(r"stemplayer-audit-[0-9a-f]{6}", name)
    app = name.replace("stemplayer", "stem-demucs")
    assert re.fullmatch(
        r"https://dawsonxiong--" + app + r"-separate-api(?:\.us-east)?\.modal\.run",
        endpoint,
    )
    [original] = re.findall(
        r'"id": "([0-9a-f]{32})"', (root / "wrangler.jsonc").read_text()
    )
    if not re.fullmatch("[0-9a-f]{32}", kv) or kv == original:
        raise ValueError("Create an isolated KV namespace first")
    if any((p / ".git").exists() for p in (root, *root.parents)):
        raise ValueError("Use git archive in a fresh directory outside the checkout")

    def change(file, before, after):
        path = root / file
        text = path.read_text()
        assert text.count(before) == 1
        path.write_text(text.replace(before, after))

    cfg = "wrangler.jsonc"
    change(cfg, '"name": "stemplayer"', f'"name": "{name}"')
    change(cfg, original, kv)
    change(cfg, "https://dawsonxiong--stem-demucs-separate-api.modal.run", endpoint)
    change(cfg, '["R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "WEBHOOK_SECRET"]', "[]")
    change(
        "app/lib/constants.ts", "SEPARATIONS_PER_HOUR = 5", "SEPARATIONS_PER_HOUR = 20"
    )
    change(
        "app/api/upload/route.ts",
        "const taskId = crypto.randomUUID();",
        'const taskId = JSON.parse((env as any)["TICKET_" + request.headers.get("x-bench-run")]).task;',
    )
    file = root / "app/lib/utils/presigned.ts"
    code = file.read_text()
    file.write_text(
        code[: code.index("  if (!env.R2_ACCESS_KEY_ID")]
        + """  for (let i = 0; i < 16; i++) {
    const ticket = JSON.parse((env as any)["TICKET_"+i]);
    if (ticket.urls[key]) return ticket.urls[key];
  }
  throw Error("Unknown bench key");
}
"""
    )
    change(
        "worker/index.ts",
        "    if (route) return live",
        """    if (!route?.[2] && new URL(request.url).pathname !== "/api/webhook" && (!(env as any).BENCH_AUTH || request.headers.get("x-bench-auth") !== (env as any).BENCH_AUTH)) return new Response("Private", {status:403});
    if (route) return live""",
    )
    change("modal/app.py", 'modal.App("stem-demucs")', f'modal.App("{app}")')
    change(
        "modal/app.py",
        'modal.Secret.from_name("stemplayer-webhook")',
        'modal.Secret.from_dict({"WEBHOOK_SECRET": os.getenv("AUDIT_WEBHOOK", os.getenv("WEBHOOK_SECRET", ""))})',
    )


if __name__ == "__main__":
    patch(Path.cwd().resolve(), *sys.argv[1:])
