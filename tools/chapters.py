"""Run notebook sources and export complete GitHub chapters, including results."""
import argparse
import base64
import os
import re
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


PRE = ["", "1", "1", "1 3", "4", "2 3", "5 6", "6", "1", "3 9", "10", "6 10",
       "5 11", "7 11 12", "2 6", "8 15", "15 16", "15 17", "10 18", "2 8",
       "3 8", "7 10", "21 22", "1 3", "7 24", "2 24", "10 26", "26", "1 24",
       "13 29", "7 9", "2 31", "1 32"]

TOPICS = {
    "foundations": range(1, 4),
    "classical-optimization": range(4, 9),
    "molecular-optimization": range(9, 15),
    "transition-states": range(15, 20),
    "modern-methods": range(20, 24),
    "excited-states": range(24, 31),
    "conformers": range(31, 34),
}


def topic(number):
    return next(name for name, numbers in TOPICS.items() if number in numbers)


def organized(md):
    def nested(m):
        return f"/chapters/{topic(int(m[1]))}/{m[1]}-"
    return re.sub(r"/chapters/(\d\d)-", nested, md).replace(
        "](../figures/", "](../../figures/")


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
    md = "\n\n".join(parts) + "\n"
    number = int(path.stem[:2])
    chapters = ROOT / "chapters"
    if number <= 19:
        # Retain the complete text at every previously published URL.
        save(chapters / (path.stem + ".md"), md.encode(), check)
    folder = chapters / topic(number)
    if not check:
        folder.mkdir(exist_ok=True)
    nested = organized(md)
    def neighbor(i, label):
        match = next((ROOT / "notebooks").glob(f"{i:02d}-*.ipynb"), None)
        return f"[{label}{i:02d}](../{topic(i)}/{match.stem}.md)" if match else ""

    title, body = nested.split("\n", 1)
    needs = " · ".join(neighbor(int(i), "") for i in PRE[number-1].split())
    nav = [neighbor(number-1, "← "), "[All chapters](../../LEARNING.md)",
           "[Topic](README.md)", "[Theory](../../THEORY.md)", neighbor(number+1, "Next ")]
    line = " · ".join(filter(None, nav))
    if needs:
        line += "  |  Helpful first " + needs
    notebook = path.name
    run_url = f"https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/{notebook}"
    # The standalone notebook has its own navigation. Replace it in the topic view.
    body = body.strip().split("\n\n", 2 if number >= 20 else 1)[-1]
    run_links = f"[Open in Google Colab]({run_url}) · [Notebook](../../notebooks/{notebook})"
    nested = f"{title}\n\n{line}\n\n{run_links}\n\n{body}"
    if number == 19:
        nested += "\n[Continue to Chapter 20](../modern-methods/20-hessian-products.md)\n"
    save(folder / (path.stem + ".md"), nested.encode(), check)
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
    parser.add_argument("--only", choices=[f"{i:02d}" for i in range(1, 34)], default="")
    args = parser.parse_args()
    for path in sorted((ROOT / "notebooks").glob(args.only + "*.ipynb")):
        chapter(path, args.run, args.check)
