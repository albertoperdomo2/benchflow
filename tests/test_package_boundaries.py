"""Keep control-plane and tracking dependencies out of the portable result packages."""

import ast
from importlib.util import resolve_name
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "benchflow"
CLUSTER_MODULES = {"cluster", "kube", "kueue", "remote_jobs", "target_cluster"}
TRACKING_MODULES = {"mlflow", "mlflow_compat", "mlflow_upload"}


def _imports(path: Path):
    package = ".".join(("benchflow", *path.parent.relative_to(PACKAGE).parts))
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield node.lineno, f"{module}.{alias.name}"


def test_package_import_boundaries():
    violations = []
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE).with_suffix("")
        owner = relative.parts[0]
        pure_reader = owner == "benchmarks" and any(
            part in {"reader", "readers", "metrics", "comparability"}
            for part in relative.parts[1:]
        )
        forbidden = set()
        if owner != "cli":
            forbidden.add("cli")
        if owner in {"bundle", "reporting"} or pure_reader:
            forbidden.update(CLUSTER_MODULES | TRACKING_MODULES)
        if owner == "mlflow":
            forbidden.update(CLUSTER_MODULES)
        if owner in {"bundle", "reporting", "mlflow"}:
            forbidden.update({"commands", "orchestration", "toolbox"})
        if owner in {"platforms", "features", "benchmarks", "captures"}:
            forbidden.update({"commands", "orchestration"})

        for line, imported in _imports(path):
            parts = imported.split(".")
            if parts[0] == "benchflow" and len(parts) > 1:
                dependency = parts[1]
                if owner == "contracts" and dependency != "contracts":
                    # The existing RunPlan contract is a re-export of data in models.py.
                    if (
                        relative.parts == ("contracts", "run_plan")
                        and dependency == "models"
                    ):
                        continue
                    violations.append(f"{relative}:{line} imports {imported}")
                elif dependency in forbidden:
                    violations.append(f"{relative}:{line} imports {imported}")
            elif parts[0] == "mlflow" and (
                owner in {"bundle", "reporting"} or pure_reader
            ):
                violations.append(f"{relative}:{line} imports {imported}")
    assert not violations, "\n".join(violations)
