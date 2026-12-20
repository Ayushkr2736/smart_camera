import base64, json, sys, time
sys.path.insert(0, ".")
from smartcam.catalogue import Catalogue
from smartcam.config import CATALOGUE_DB
from smartcam.orchestrator import LocalChildren, Orchestrator
OUT = sys.argv[1]
db = Catalogue(CATALOGUE_DB)
orch = Orchestrator(LocalChildren(db), db, write=False, parent_fallback=False)
orch.process(base64.b64encode(open("demo/1_normal.jpg", "rb").read()).decode(), "warmup")
res = {}
for k in ("1_normal", "2_low_confidence", "3_failure"):
    fr = orch.process(base64.b64encode(open(f"demo/{k}.jpg", "rb").read()).decode(), k)
    res[k] = fr.model_dump(mode="json")
fr = orch.process(base64.b64encode(b"not an image").decode(), "corrupt")
res["corrupt"] = fr.model_dump(mode="json")
for k, v in res.items():
    for o in v["objects"]: o.pop("crop_b64", None)
json.dump(res, open(OUT, "w"), indent=1)
for k, v in res.items():
    print(k, v["status"], v["latency_ms"], [(o.get("part_name"), o["action"], o["acted"], o["reason"][:50]) for o in v["objects"]])
