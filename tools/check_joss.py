"""Offline repository checks. Use --submission to reject unfinished author fields."""
import argparse
import ast
from pathlib import Path
import re
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = [
    "Summary", "Statement of need", "State of the field", "Software design",
    "Research impact statement", "AI usage disclosure", "Acknowledgements", "References",
]


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", action="store_true", help="Fail on draft markers")
    args = parser.parse_args()
    errors = []
    project = tomllib.loads(read("pyproject.toml"))["project"]
    version = project["version"]
    tree = ast.parse(read("src/maxwell_mlx/__init__.py"))
    versions = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)]
    if versions != [version] or f'version: "{version}"' not in read("CITATION.cff").splitlines():
        errors.append("Align versions in pyproject.toml, __init__.py and CITATION.cff")
    body = read("paper/paper.md").split("\n---\n", 1)[-1]
    headings = re.findall(r"^# (.+)$", body, re.M)
    for section in SECTIONS:
        if section not in headings:
            errors.append(f"Missing paper section: {section}")
    keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)", read("paper/paper.bib")))
    citations = set(re.findall(r"@([A-Za-z][\w:.-]*[A-Za-z0-9])", body))
    if citations - keys:
        errors.append(f"Missing bibliography keys: {sorted(citations - keys)}")
    documents = ["README.md", "README_zh.md", "CONTRIBUTING.md", "CHANGELOG.md",
                 "benchmarks/README.md", "benchmarks/comparison/README.md", "examples/README.md", "docs/api.md",
                 "docs/research.md", "docs/feedback.md", "docs/joss/README.md",
                 "docs/joss/author_review.md", "docs/devlog/10_joss_readiness.md", "paper/paper.md"]
    links = 0
    for name in documents:
        for link, image in re.findall(r'\]\(([^ )]+)\)|src="([^"]+)"', read(name)):
            ref = (link or image).split("#", 1)[0]
            if not ref or "://" in ref:
                continue
            links += 1
            if not (ROOT / name).parent.joinpath(ref).exists():
                errors.append(f"Broken local reference in {name}: {ref}")
    print(f"Version {version}, {len(citations)} cited keys, {links} local paths")
    if re.search(r"Draft status|\bTODO\b|\bTBD\b", body, re.I):
        print("Draft markers remain. Author review is pending.")
        if args.submission:
            errors.append("Complete and verify author statements before submission")
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
