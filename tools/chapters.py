"""Run notebook sources and export complete GitHub chapters, including results."""
import argparse
import base64
import os
import re
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def chapter(path, run, check):
    book = nb.read(path, as_version=4)
    if run:
        os.environ["MO_BATCH"] = "1"
        NotebookClient(book, timeout=600, kernel_name="python3",
                       record_timing=False, store_widget_state=False).execute()
        book.metadata.pop("language_info", None)
        nb.write(book, path)
    nb.validate(book)
    parts = []
    count = 0
    for cell in book.cells:
        if cell.cell_type == "markdown":
            md = re.sub(r"(?ms)^\$\$\n(.*?)\n\$\$$", r"```math\n\1\n```", cell.source)
            assert "$$" not in md
            if r"\operatorname{" in md:
                raise ValueError(f"{path.name}: GitHub blocks operatorname. Use mathrm instead.")
            parts.append(md)
            continue
        assert cell.execution_count is not None
        parts.append("```python\n" + cell.source + "\n```")
        for out in cell.outputs:
            if out.output_type == "stream":
                assert out.name == "stdout", out.text
                if out.text.strip():
                    clean = "\n".join(line.rstrip() for line in out.text.rstrip().splitlines())
                    parts.append("```text\n" + clean + "\n```")
            elif "image/png" in out.get("data", {}):
                count += 1
                name = f"{path.stem}-{count}.png"
                save(ROOT / "figures" / name, base64.b64decode(out.data["image/png"]), check)
                parts.append(f"![{cell.metadata['alt']}](../figures/{name})")
            else:
                raise ValueError(str(out)[:300])
    assert count >= 2
    save(ROOT / "chapters" / (path.stem + ".md"), ("\n\n".join(parts) + "\n").encode(), check)
    print(path.stem, len(book.cells), "cells,", count, "figures")


def save(path, data, check):
    if check:
        if path.read_bytes() != data:
            raise ValueError(f"Stale export {path}")
    else:
        path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", action="store_true")
    group.add_argument("--check", action="store_true")
    parser.add_argument("--only", choices=[f"{i:02d}" for i in range(1, 15)], default="")
    args = parser.parse_args()
    for path in sorted((ROOT / "notebooks").glob(args.only + "*.ipynb")):
        chapter(path, args.run, args.check)
