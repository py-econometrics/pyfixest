"""Check generated API navigation and documented function and constructor parameters."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

import griffe
import yaml


def registered_pages(config: dict) -> list[tuple[str, list[str]]]:
    """Read explicit page destinations, including combined object pages."""
    pages = []
    for section in config["quartodoc"]["sections"]:
        for entry in section["contents"]:
            if isinstance(entry, str):
                pages.append((entry, [entry]))
            elif entry.get("kind") == "page":
                names = [
                    item if isinstance(item, str) else item["name"]
                    for item in entry["contents"]
                ]
                pages.append((entry["path"], names))
            else:
                pages.append((entry["name"], [entry["name"]]))
    return pages


def _prose(text: str) -> str:
    return re.sub(r"(?ms)^([ \t]*)```[^\n]*\n.*?^\1```[^\n]*$", "", text)


def _anchors(text: str) -> set[str]:
    text = _prose(text)
    anchors = set(re.findall(r"\{\s*#([^\s}]+)", text))
    anchors.update(re.findall(r'<[^>]+\bid=["\']([^"\']+)', text))
    for heading in re.findall(r"(?m)^#{1,6}\s+(.+)$", text):
        if re.search(r"\{[^}]*#[^\s}]+[^}]*\}\s*$", heading):
            continue
        heading = re.sub(r"\{[^}]*\}\s*$", "", heading)
        heading = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", heading)
        # Pandoc's auto identifiers: keep word characters, hyphens and
        # periods, and drop everything before the first letter.
        slug = re.sub(r"[^\w\s.-]", "", heading.lower()).strip()
        slug = re.sub(r"^[\W\d_]+", "", re.sub(r"\s+", "-", slug))
        anchors.add(slug or "section")
    return anchors


def check_links(docs: Path, pages: list[Path]) -> list[str]:
    """Resolve local destinations and fragments from source Markdown."""
    issues = []
    for page in pages:
        text = _prose(page.read_text())
        for match in re.finditer(r"\]\(([^)\s]+)\)", text):
            link = match.group(1)
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc:
                continue
            target = (
                docs / parsed.path.lstrip("/")
                if parsed.path.startswith("/")
                else page.parent / parsed.path
            )
            if not parsed.path:
                target = page
            if target.suffix == ".html":
                target = next(
                    (
                        target.with_suffix(suffix)
                        for suffix in (".qmd", ".md", ".ipynb")
                        if target.with_suffix(suffix).exists()
                    ),
                    target,
                )
            if not target.is_file():
                issues.append(f"{page.relative_to(docs)}: missing target {link}")
            elif (
                parsed.fragment
                and target.suffix in {".qmd", ".md"}
                and unquote(parsed.fragment) not in _anchors(target.read_text())
            ):
                issues.append(f"{page.relative_to(docs)}: missing anchor {link}")
    return issues


def _parameter_sections(obj) -> list:
    if obj.docstring is None:
        return []
    return [
        section
        for section in obj.docstring.parsed
        if section.kind.value == "parameters"
    ]


def check_parameters(package, names: list[str]) -> list[str]:
    """Compare function and constructor signatures with NumPy parameter sections."""
    issues = []
    for name in names:
        obj = package[name]
        if obj.is_alias:
            # Native dependency types (for example within.Preconditioner) have
            # no statically loaded target in this package-only signature audit.
            if not obj.target_path.startswith(f"{package.path}."):
                continue
            obj = obj.final_target
        if not (obj.is_function or obj.is_class) or obj.docstring is None:
            continue
        sections = _parameter_sections(obj)
        # A class documents its constructor in a Parameters section; classes
        # built internally document their attributes instead.
        if obj.is_class and not sections:
            continue
        permitted = {
            parameter.name
            for parameter in obj.parameters
            if parameter.name not in {"self", "cls"}
        }
        required = {
            parameter.name
            for parameter in obj.parameters
            if parameter.name in permitted
            and parameter.kind
            not in {
                griffe.ParameterKind.var_keyword,
                griffe.ParameterKind.var_positional,
            }
        }
        if obj.is_class:
            # A subclass documents only the fields its documented bases lack.
            required -= {
                parameter.name
                for base in obj.mro()
                if _parameter_sections(base)
                for parameter in base.parameters
            }
        documented = [
            parameter.name.lstrip("*")
            for section in sections
            for parameter in section.value
        ]
        missing = required - set(documented)
        repeated = [
            parameter for parameter, count in Counter(documented).items() if count > 1
        ]
        if missing:
            issues.append(f"{name}: undocumented parameters {sorted(missing)}")
        if repeated:
            issues.append(f"{name}: duplicate parameter entries {repeated}")
        accepts_kwargs = any(
            parameter.kind == griffe.ParameterKind.var_keyword
            for parameter in obj.parameters
        )
        if not accepts_kwargs:
            extras = set(documented) - permitted
            if extras:
                issues.append(
                    f"{name}: parameters absent from signature {sorted(extras)}"
                )
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--docs-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs"
    )
    args = parser.parse_args()
    docs = args.docs_dir.resolve()
    config = yaml.safe_load((docs / "_quarto.yml").read_text())
    registered = registered_pages(config)
    issues = []
    folded = [path.casefold() for path, _ in registered]
    for path, count in Counter(folded).items():
        if count > 1:
            issues.append(
                f"Reference page collision on case-insensitive filesystems: {path}"
            )
    for path, _ in registered:
        if not (docs / "reference" / f"{path}.qmd").is_file():
            issues.append(f"Missing generated page: {path}; run pixi run docs-build")
    pages = sorted((docs / "reference").glob("*.qmd"))
    pages += sorted((docs / "reference-guide").glob("*.qmd"))
    issues.extend(check_links(docs, pages))
    package = griffe.load(
        "pyfixest",
        search_paths=[docs.parent],
        docstring_parser="numpy",
        allow_inspection=False,
    )
    issues.extend(
        check_parameters(package, [name for _, names in registered for name in names])
    )
    if issues:
        raise SystemExit("\n".join(issues))
    print(
        f"Reference checks passed: {len(registered)} registered pages, {len(pages)} pages checked."
    )


if __name__ == "__main__":
    main()
