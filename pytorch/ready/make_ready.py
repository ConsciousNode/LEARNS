# Builds the ready-to-import notebooks from ../LEARNS_v0.0018.ipynb with the SETTINGS block filled in.
import json, os
here = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(os.path.join(here, "..", "LEARNS_v0.0018.ipynb")))
def variant(preset, prep_only, data_from, out, title):
    v = json.loads(json.dumps(nb))
    c = v["cells"][2]; s = "".join(c["source"])
    for k, val in (("LEARNS_PRESET", preset), ("LEARNS_PREP_ONLY", prep_only), ("LEARNS_DATA_FROM", data_from)):
        assert f'"{k}": "",' in s
        s = s.replace(f'"{k}": "",', f'"{k}": "{val}",', 1)
    c["source"] = s
    head = "".join(v["cells"][0]["source"]); i = head.index(" — ")
    v["cells"][0]["source"] = head[:i] + f" · {title}" + head[i:]
    json.dump(v, open(os.path.join(here, out), "w"), indent=1)
    print(out, os.path.getsize(os.path.join(here, out)), "bytes")
variant("100m", "1", "", "prep_16k_100m_cpu.ipynb", "prep: 16k tokenizer + data for 30m–100m (CPU session)")
variant("100m", "", "auto", "train_100m_2xT4.ipynb", "train 100m on 2×T4 (reuses the prep)")
