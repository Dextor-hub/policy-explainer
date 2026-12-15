"""Fetch the three policy wordings listed in explainer/config.py into data/policies/."""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from explainer import config  # noqa: E402

config.POLICIES.mkdir(parents=True, exist_ok=True)
for pid, info in config.CATALOG.items():
    out = config.POLICIES / f"{pid}.pdf"
    if out.exists():
        print("have ", out.name)
        continue
    req = urllib.request.Request(info["url"], headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=120).read()
    if not data.startswith(b"%PDF"):
        sys.exit(f"{pid}: got something other than a PDF; download {info['url']} by hand")
    out.write_bytes(data)
    print("saved", out.name)
