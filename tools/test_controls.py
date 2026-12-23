"""Exercise each notebook's live widget observers in a clean Jupyter kernel."""
import os
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

os.environ.pop("MO_BATCH", None)
ROOT = Path(__file__).resolve().parents[1]
PROBE = """
# Intercept only the final display. Trigger actual ipywidgets value changes.
records = []
def display(obj):
    records.append(obj)

def change_values():
    box = next(item for item in records if isinstance(item, widgets.VBox))
    assert isinstance(records[-1], Image)
    for control in box.children[:-1]:
        if isinstance(control, widgets.ToggleButtons):
            values = list(control.options)
        else:
            values = [control.min, control.max]
        for value in values:
            if value != control.value:
                before = records[-1].data
                control.value = value
                assert before != records[-1].data, (control.description, value)
    assert not plt.get_fignums()
"""

for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    book = nb.read(path, as_version=4)
    targets = [c for c in book.cells if c.cell_type == "code" and "\nexplore(" in c.source]
    assert len(targets) == 1
    cell = targets[0]
    cell.source = PROBE + "\n" + cell.source + "\nchange_values()"
    NotebookClient(book, timeout=600, kernel_name="python3",
                   store_widget_state=False).execute()
    print(path.stem, "widget callbacks passed", flush=True)
