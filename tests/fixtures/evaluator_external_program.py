"""Tiny executable for testing file-based integration; no framework imports."""
import json
from pathlib import Path
import sys


request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if request["fail"]:
    print("deliberate external fixture failure", file=sys.stderr)
    raise SystemExit(7)
fraction_sum = sum(
    treatment["fraction"]
    for placement in request["inventory"]["placements"]
    for treatment in placement["design"]["treated"]
)
response = {
    "event_recharge_proxy": {
        "basin": {
            "baseline": 100.0,
            "scenario": 100.0 + fraction_sum + request["seed"] % 7,
        },
    },
}
Path(sys.argv[2]).write_text(json.dumps(response), encoding="utf-8")
