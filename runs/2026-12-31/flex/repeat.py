"""Repeat the notebook's own cells: all nine runs on the installed libtpu, then 1a/2a/2c on libtpu 0.0.50 loaded by path."""
import json, glob, importlib.metadata as md, platform, subprocess, sys, zipfile
nb = json.load(open("/work/nb.ipynb"))
code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
g = {"__name__": "__main__"}
for i in (0, 1, 2): exec(compile(code[i], f"cell{i+1}", "exec"), g)
print("[rep] env python", platform.python_version(), "libtpu", md.version("libtpu"), flush=True)
RUNS = [("1a","stock",None),("1b","stock","stock"),("1c","stock","repack"),("2a","repack",None),("2b","repack","stock"),
        ("2c","repack","repack"),("3a","plain",None),("3b","plain","plain"),("3c","plain","repack")]
out = {}
def go(tag, labels):
    g["RESULTS"].clear()
    for l, m, d in RUNS:
        if l in labels:
            print(f"[rep] {tag} {l}", flush=True)
            g["run"](l, m, d)
            out.setdefault(tag, {})[l] = g["RESULTS"][l]
            json.dump(out, open("/work/repeat.json", "w"), indent=1)
go("libtpu-" + md.version("libtpu"), [r[0] for r in RUNS])
subprocess.run([sys.executable,"-m","pip","download","-q","--no-deps","-d","/tmp/w","libtpu==0.0.50"], check=True)
zipfile.ZipFile(glob.glob("/tmp/w/libtpu-0.0.50*.whl")[0]).extractall("/tmp/libtpu050")
g["LIBTPU"] = glob.glob("/tmp/libtpu050/**/libtpu.so", recursive=True)[0]
print("[rep] now using", g["LIBTPU"], flush=True)
go("libtpu-0.0.50", ["1a", "2a", "2c"])
g["stop_server"]()
print("[rep] OK", flush=True)
