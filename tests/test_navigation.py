"""Check every chapter destination offline, including case on macOS."""
from pathlib import Path
import json
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPO = "Dilawars9/molecular-optimization/blob/main/"


class Navigation(unittest.TestCase):
    def test_local_links(self):
        paths = [*ROOT.glob("*.md"),*ROOT.glob("*/*.md"),*ROOT.glob("*/*/*.md")]
        for path in paths:
            text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
            for link in re.findall(r"\]\(([^)]+)\)", text):
                if REPO in link:
                    target = ROOT / link.split(REPO)[1]
                elif link.startswith(("#","http:","https:")):
                    continue
                else:
                    target = path.parent / link.split("#")[0]
                self.assertTrue(target.exists(),(path,link))
                self.assertIn(target.name, [p.name for p in target.parent.iterdir()],(path,link))

    def test_entry_points(self):
        home = (ROOT/"README.md").read_text()
        index = (ROOT/"LEARNING.md").read_text()
        books = sorted((ROOT/"notebooks").glob("*.ipynb"))
        self.assertEqual(len(books),33)
        for i,p in enumerate(books,1):
            self.assertTrue(p.stem.startswith(f"{i:02d}-"))
            views = list((ROOT/"chapters").glob("*/"+p.stem+".md"))
            self.assertEqual(len(views),1)
            view = views[0]
            url = "https://colab.research.google.com/github/"+REPO+"notebooks/"+p.name
            for content in (home,index,view.read_text()):
                self.assertIn(url,content)
            for content in (home,index):
                self.assertIn(str(view.relative_to(ROOT)),content)
            for j in (i-1,i+1):
                if 1<=j<=len(books):
                    self.assertIn(books[j-1].stem+".md",view.read_text())
            for c in json.loads(p.read_text())["cells"]:
                source = "".join(c["source"])
                self.assertNotIn("INCLUDE_",source)
                self.assertNotIn("/private/tmp/",source)
                if c["cell_type"]=="markdown":
                    for href in re.findall(r"\]\(([^)]+)\)",source):
                        if REPO in href:
                            self.assertTrue((ROOT/href.split(REPO)[1]).is_file(),href)

    def test_bibliography(self):
        text = (ROOT/"REFERENCES.bib").read_text()
        keys = re.findall(r"@\w+\{([^,]+),",text)
        self.assertEqual(len(set(keys)),len(keys))
        self.assertEqual(text.count("{"),text.count("}"))
        self.assertNotIn("FAILED",text)
        for md in (ROOT/"chapters").glob("*/*.md"):
            if md.name[:2].isdigit() and int(md.name[:2])>=20:
                for link in re.findall(r"https://doi.org/(\S+?)\)(?=[., ]|$)",md.read_text(),re.M):
                    self.assertIn(link.lower(),text.lower(),md.name)
