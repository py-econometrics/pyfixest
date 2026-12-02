"""Check generated API navigation, reference links, renderer maps, and documented parameters."""

from __future__ import annotations

import argparse
import importlib.util
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

import griffe
import yaml


def registered_pages(config: dict) -> list[tuple[str, list[str]]]:
    """Read explicit page destinations and documented object/member names."""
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
                names = [entry["name"]]
                for member in entry.get("members", ()):
                    member_name = member if isinstance(member, str) else member["name"]
                    names.append(f"{entry['name']}.{member_name}")
                pages.append((entry["name"], names))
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


def _iter_links(text: str):
    for match in re.finditer(r'\]\(([^)\s]+)(?:\s+"[^"]*")?\)', text):
        yield match.group(1)


def _check_link_target(docs: Path, page: Path, link: str) -> str | None:
    parsed = urlsplit(link)
    if parsed.scheme or parsed.netloc:
        return None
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
        return f"{page.relative_to(docs)}: missing target {link}"
    if (
        parsed.fragment
        and target.suffix in {".qmd", ".md"}
        and unquote(parsed.fragment) not in _anchors(target.read_text())
    ):
        return f"{page.relative_to(docs)}: missing anchor {link}"
    return None


def check_links(
    docs: Path,
    pages: list[Path],
    incoming_pages: list[Path] | None = None,
) -> list[str]:
    """Resolve local destinations from reference pages and incoming reference links."""
    issues = []
    for page in pages:
        text = _prose(page.read_text())
        for link in _iter_links(text):
            issue = _check_link_target(docs, page, link)
            if issue:
                issues.append(issue)
    for page in incoming_pages or ():
        text = _prose(page.read_text())
        for link in _iter_links(text):
            if link.startswith(("/reference/", "/reference-guide/")):
                issue = _check_link_target(docs, page, link)
                if issue:
                    issues.append(issue)
    return issues


def _rendered_non_reference_pages(docs: Path, config: dict) -> list[Path]:
    excluded = [
        pattern.lstrip("!")
        for pattern in config.get("project", {}).get("render", ())
        if isinstance(pattern, str) and pattern.startswith("!")
    ]
    pages = []
    for suffix in ("*.qmd", "*.md"):
        for path in sorted(docs.rglob(suffix)):
            rel = path.relative_to(docs).as_posix()
            if rel.startswith(("reference/", "reference-guide/", "_site/", "_freeze/")):
                continue
            if any(
                rel == ex.rstrip("/") or rel.startswith(ex.rstrip("/") + "/")
                for ex in excluded
            ):
                continue
            pages.append(path)
    return pages


def _parameter_sections(obj) -> list:
    if obj.docstring is None:
        return []
    return [
        section
        for section in obj.docstring.parsed
        if section.kind.value == "parameters"
    ]


def _resolve_object(package, name: str):
    parts = name.split(".")
    try:
        obj = package[name]
    except KeyError:
        if len(parts) < 2:
            raise
        parent = package[".".join(parts[:-1])]
        if parent.is_alias and parent.target_path.startswith(f"{package.path}."):
            parent = parent.final_target
        obj = parent.all_members[parts[-1]]
    if obj.is_alias:
        if not obj.target_path.startswith(f"{package.path}."):
            return None
        obj = obj.final_target
    return obj


def check_parameters(package, names: list[str]) -> list[str]:
    """Compare function, method, and constructor signatures with NumPy parameter sections."""
    issues = []
    seen: set[str] = set()
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        obj = _resolve_object(package, name)
        if obj is None:
            # Native dependency types (for example within.Preconditioner) have
            # no statically loaded target in this package-only signature audit.
            continue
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


def check_renderer(
    docs: Path, package, registered: list[tuple[str, list[str]]]
) -> list[str]:
    """Verify _renderer.py parameter groups and _INSTANCE_ACCESS entries stay in sync."""
    renderer_path = docs / "_renderer.py"
    spec = importlib.util.spec_from_file_location("_pyfixest_renderer", renderer_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    issues = []
    grouped = {name for names in module._PARAMETER_GROUPS.values() for name in names}
    for api_name in (
        "estimation.api.feols.feols",
        "estimation.api.fepois.fepois",
        "estimation.api.feglm.feglm",
        "estimation.api.quantreg.quantreg",
    ):
        obj = _resolve_object(package, api_name)
        assert obj is not None
        params = {p.name for p in obj.parameters}
        ungrouped = sorted(params - grouped)
        if ungrouped:
            issues.append(
                f"_renderer._PARAMETER_GROUPS missing parameters of {api_name}: {ungrouped}"
            )

    registered_by_class: dict[str, str] = {}
    for _, names in registered:
        for name in names:
            registered_by_class[name.split(".")[-1]] = name
    for cls_name in module._INSTANCE_ACCESS:
        if cls_name not in registered_by_class:
            issues.append(
                f"_renderer._INSTANCE_ACCESS entry {cls_name!r} is not registered in _quarto.yml"
            )
            continue
        obj = _resolve_object(package, registered_by_class[cls_name])
        if obj is None or not obj.is_class:
            issues.append(
                f"_renderer._INSTANCE_ACCESS entry {cls_name!r} does not resolve to a class"
            )
            continue
        has_members = any(
            not member.name.startswith("_")
            and "classmethod" not in member.labels
            and (member.is_function or "property" in member.labels)
            for member in obj.members.values()
        )
        if not has_members:
            issues.append(
                f"_renderer._INSTANCE_ACCESS entry {cls_name!r} has no public methods or properties"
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
    incoming_pages = _rendered_non_reference_pages(docs, config)
    issues.extend(check_links(docs, pages, incoming_pages=incoming_pages))
    package = griffe.load(
        "pyfixest",
        search_paths=[docs.parent],
        docstring_parser="numpy",
        allow_inspection=False,
    )
    issues.extend(
        check_parameters(package, [name for _, names in registered for name in names])
    )
    issues.extend(check_renderer(docs, package, registered))
    if issues:
        raise SystemExit("\n".join(issues))
    print(
        f"Reference checks passed: {len(registered)} registered pages, "
        f"{len(pages)} reference pages and {len(incoming_pages)} site pages checked."
    )


if __name__ == "__main__":
    main()
