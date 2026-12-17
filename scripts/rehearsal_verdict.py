"""L4 rehearsal verdict (rule fixed 2026-11-19, before the runs): WSD vs cosine at 50k steps on FineWeb.
PASS iff each arm's WSD test ppl is within ±2% of its cosine test ppl AND the A2-vs-A0 gap differs by
less than 1 point between the schedules."""
import json
import sys
from pathlib import Path

R = Path("runs/rehearsal")
cos = {a: json.loads((R / "results" / f"L4-{a}-s1337-fwcos.json").read_text())["test_ppl"] for a in ("A0", "A2")}
wsd = {a: json.loads((R / f"wsd-{a}" / "result_tpp16.json").read_text())["test_512"]["ppl"] for a in ("A0", "A2")}
gap = {k: 100 * (v["A2"] - v["A0"]) / v["A0"] for k, v in (("cosine", cos), ("wsd", wsd))}
ok_arms = {a: abs(wsd[a] - cos[a]) / cos[a] * 100 for a in cos}
passed = all(d <= 2.0 for d in ok_arms.values()) and abs(gap["wsd"] - gap["cosine"]) < 1.0
for a in cos:
    print(f"{a}: cosine {cos[a]:.3f}  wsd {wsd[a]:.3f}  diff {ok_arms[a]:+.2f}%")
print(f"gap: cosine {gap['cosine']:.2f}%  wsd {gap['wsd']:.2f}%  diff {gap['wsd'] - gap['cosine']:+.2f} pt")
print("REHEARSAL", "PASS" if passed else "FAIL")
sys.exit(0 if passed else 1)
