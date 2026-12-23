"""Build the short learning index and topic guides from notebook titles."""
import argparse
import json

from chapters import ROOT, PRE, TOPICS, topic, save

COLAB = "https://colab.research.google.com/github/Dilawars9/molecular-optimization/blob/main/notebooks/"
NAMES = ["Foundations", "Classical optimization", "Molecular coordinates and optimization",
         "Transition states and paths", "Modern methods", "Excited states and crossings",
         "Conformers and free energies"]
GOALS = [
    "Rebuild RHF energy, explore dissociation and map water.",
    "Remove rigid motion, change masses and classify vibrations.",
    "Check analytic gradients, difference formulas and automatic differentiation.",
    "Compare metrics and diagnose oscillating steps.",
    "Implement Armijo and strong Wolfe steps.",
    "Identify bad Newton directions and transform Hessians.",
    "Use secant equations to relax formaldehyde.",
    "Compare trust-region steps on water and ammonia.",
    "Construct signed peroxide torsions.",
    "Derive the Wilson matrix and identify redundancy.",
    "Iterate a nonlinear Cartesian back-transformation.",
    "Build and scale geometry-dependent force constants.",
    "Preserve a constraint while relaxing the remaining coordinates.",
    "Check an internal-coordinate solver against geomeTRIC.",
    "Find the planar ammonia saddle and relax both pyramids.",
    "Partition uphill and downhill modes in HCN and fluoride exchange.",
    "Connect HCN and HNC and assess integration error.",
    "Turn a band maximum into a verified saddle.",
    "Compare geometric interpolation and electronic strings.",
    "Recover a peroxide mode with products and solve a truncated Newton step.",
    "Condition a Gaussian process on water energies and gradients.",
    "Fit a permutation-invariant potential and initialize BFGS.",
    "Replay six starts under a fixed budget, then charge training.",
    "Rebuild the singlet CIS matrix and track formaldehyde excitations.",
    "Relax an excited geometry and check six independent curvatures.",
    "Use determinant overlaps to resolve two splitting directions in H₃.",
    "Find the minimum along the H₃ intersection seam.",
    "Transport a real wavefunction around two different loops.",
    "Bracket a spin crossing of methylene and audit both roots.",
    "Minimize on the crossing seam and test the Lagrangian Hessian.",
    "Enumerate difluoroethane rotamers and compare mirror-related wells.",
    "Separate electronic, zero-point, thermal and rotational terms.",
    "Rebuild the MP2 correction and quantify population sensitivity.",
]
FILES = {int(p.name[:2]):p for p in sorted((ROOT / "notebooks").glob("*.ipynb"))}
TITLES = {i: "".join(json.loads(p.read_text())["cells"][0]["source"]).splitlines()[0][2:]
          for i,p in FILES.items()}


def chapter_url(i):
    return f"chapters/{topic(i)}/{FILES[i].stem}.md"


def prerequisites(i,prefix=""):
    return " · ".join(f"[{int(j):02d}]({prefix}{chapter_url(int(j))})"
                      for j in PRE[i-1].split()) or "Start here"


def table(numbers,prefix=""):
    lines = ["| Read the full chapter | Helpful first | What you will calculate | Run |",
             "| --- | --- | --- | --- |"]
    for i in numbers:
        lines.append(f"| [{TITLES[i]}]({prefix}{chapter_url(i)}) | {prerequisites(i,prefix)} | "
                     f"{GOALS[i-1]} | [Colab]({COLAB}{FILES[i].name}) |")
    return "\n".join(lines)


def build(check):
    if set(FILES) != set(range(1,len(GOALS)+1)):
        raise ValueError("Update chapter numbers and learning goals")
    front = """# Learning guide

[Home](README.md) · [Theory and code](THEORY.md) · [Reading notes](REFERENCES.md) · [Python package](src/insideopt) · [Examples](examples)

**Choose a question.** The prerequisite numbers jump to the relevant calculation. Each Colab notebook includes its own data and setup. Run the cells in order on a CPU. The full text includes saved outputs and figures.

"""
    jump = []
    sections = []
    for name,(group,numbers) in zip(NAMES,TOPICS.items()):
        first,last = numbers.start,numbers.stop-1
        label = f"{first:02d}–{last:02d} · {name}"
        jump.append(f"[{label}](chapters/{group}/)")
        sections.append(f"## {label}\n\n"+table(numbers)+"\n\n[Back to top](#learning-guide)")
        page = f"# {name}\n\n[All topics](../../LEARNING.md) · [Theory](../../THEORY.md) · [References](../../REFERENCES.md)\n\n"
        page += table(numbers,"../../")+"\n\n"
        links = [f"[{TITLES[i]}](../../{chapter_url(i)})" for i in [first-1,last+1] if i in FILES]
        page += " · ".join(links)+"\n"
        save(ROOT/"chapters"/group/"README.md",page.encode(),check)
    links = "\n".join("- "+line for line in jump)
    save(ROOT/"LEARNING.md",(front+links+"\n\n"+"\n\n".join(sections)+"\n").encode(),check)
    save(ROOT/"chapters"/"README.md",("# Chapters\n\n[All 33 chapters with Colab links](../LEARNING.md)\n\n"+
         links.replace("](chapters/","](")+"\n\nThe numbered files at this level preserve existing links to Chapters 01–19. Use the topic folders for prerequisites and navigation.\n").encode(),check)
    save(ROOT/"notebooks"/"README.md",("# Notebooks\n\n[Choose a chapter](../LEARNING.md) · [Setup](../README.md#run-the-notebooks)\n\n"
        +table(FILES,"../")+"\n").encode(),check)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    build(parser.parse_args().check)
