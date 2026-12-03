from rpy2.robjects.packages import importr


def _catch_import_issue(name: str, strict: bool) -> bool | None:
    if strict:
        raise ImportError(
            f"R package {name!r} is missing. Install the extended dependencies "
            "with pixi run -e py312-r Rscript r_test_requirements.R."
        )
    else:
        print(
            f"Warning: R package {name!r} is missing. To run the extended tests, "
            "install the dependencies with pixi run -e py312-r Rscript r_test_requirements.R."
        )
        return False


def check_r_install(package_names: str | list[str], strict: bool = False) -> bool:
    """Check whether the requested R packages are installed.

    Returns `True` if all packages are available. If any are missing, raises
    `ImportError` when `strict=True` and otherwise returns `False`.
    """
    utils = importr("utils")
    package_list = package_names if isinstance(package_names, list) else [package_names]
    installed_packages = utils.installed_packages()

    package_status = []
    for package in package_list:
        if package not in installed_packages:
            package_status.append(_catch_import_issue(package, strict))
        else:
            package_status.append(True)
    return all(package_status)
