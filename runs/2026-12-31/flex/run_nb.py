"""Execute nb.ipynb cell by cell, print progress, and save nb_output.ipynb after every cell."""
import sys, time, nbformat
from nbclient import NotebookClient
nb = nbformat.read("/work/nb.ipynb", as_version=4)
n = sum(c.cell_type == "code" for c in nb.cells)
seen = [0]
def start(cell, cell_index):
    if cell.cell_type == "code":
        seen[0] += 1
        print(f"[flex] cell {seen[0]}/{n} {time.strftime('%H:%M:%S')}", flush=True)
def done(cell, cell_index, execute_reply):
    for o in cell.get("outputs", []):
        if o.output_type == "stream" and o.name == "stdout": print(o.text, flush=True)
    nbformat.write(nb, "/work/nb_output.ipynb")
try:
    NotebookClient(nb, timeout=1800, kernel_name="python3", on_cell_start=start, on_cell_executed=done).execute()
except Exception as e:
    print(f"[flex] FAILED: {type(e).__name__}\n{str(e)[-4000:]}", flush=True); code = 1
else:
    print("[flex] OK: every cell ran", flush=True); code = 0
nbformat.write(nb, "/work/nb_output.ipynb")
sys.exit(code)
