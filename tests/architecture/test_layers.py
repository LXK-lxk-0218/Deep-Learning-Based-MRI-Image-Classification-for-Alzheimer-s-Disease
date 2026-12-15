from __future__ import annotations

import ast
from pathlib import Path

from alzheimer_mri.data.checks import CHECKS

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "alzheimer_mri"
MODEL_NAMES = {"small_cnn", "resnet18", "mobilenet_v3_small"}

ALLOWED_LAYERS = {
    "common": {"common"},
    "data": {"common", "data"},
    "models": {"common", "models"},
    "model_io": {"common", "models", "model_io"},
    "metrics": {"common", "metrics"},
    "train": {"common", "data", "models", "model_io", "metrics", "train"},
    "evaluate": {"common", "data", "models", "model_io", "metrics", "evaluate"},
    "infer": {"common", "data", "models", "model_io", "infer"},
}


def _python_files(directory: Path) -> list[Path]:
    return sorted(directory.rglob("*.py"))


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    return modules


def _layer_of(module: str) -> str | None:
    parts = module.split(".")
    if len(parts) >= 2 and parts[0] == "alzheimer_mri":
        return parts[1]
    return None


def test_dependencies_only_point_downward() -> None:
    violations: list[str] = []
    for layer, allowed in ALLOWED_LAYERS.items():
        for path in _python_files(PACKAGE / layer):
            for module in _imported_modules(path):
                target = _layer_of(module)
                if target is not None and target not in allowed:
                    violations.append(
                        f"{path.relative_to(ROOT)} -> {module}（{layer} 不允许依赖 {target}）"
                    )
    assert not violations, "\n".join(violations)


def test_evaluation_and_inference_do_not_import_training() -> None:
    for layer in ("evaluate", "infer"):
        for path in _python_files(PACKAGE / layer):
            assert not any(_layer_of(module) == "train" for module in _imported_modules(path)), (
                f"{path} 不应导入 train"
            )


def test_library_code_does_not_use_print() -> None:
    violations: list[str] = []
    for layer in (*ALLOWED_LAYERS,):
        for path in _python_files(PACKAGE / layer):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "print"
                ):
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not violations, "\n".join(violations)


def test_only_timing_module_calls_the_clock() -> None:
    clock_names = {"perf_counter", "monotonic"}
    violations: list[str] = []
    for layer in ALLOWED_LAYERS:
        for path in _python_files(PACKAGE / layer):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and node.attr in clock_names
                    and path != PACKAGE / "common" / "timing.py"
                ):
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not violations, "\n".join(violations)


def test_only_common_image_module_imports_pillow() -> None:
    violations: list[str] = []
    for layer in ALLOWED_LAYERS:
        for path in _python_files(PACKAGE / layer):
            modules = _imported_modules(path)
            if (
                any(module == "PIL" or module.startswith("PIL.") for module in modules)
                and path != PACKAGE / "common" / "images.py"
            ):
                violations.append(str(path.relative_to(ROOT)))
    assert not violations, "\n".join(violations)


def test_model_specific_names_do_not_leak_into_training_evaluation_or_inference() -> None:
    violations: list[str] = []
    for layer in ("train", "evaluate", "infer"):
        for path in _python_files(PACKAGE / layer):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and node.value in MODEL_NAMES
                ):
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not violations, "\n".join(violations)


def test_each_check_is_its_own_auto_registered_package() -> None:
    checks_root = PACKAGE / "data" / "checks"
    for name in CHECKS.names():
        assert (checks_root / name / "__init__.py").is_file()
    directories = {
        path.name
        for path in checks_root.iterdir()
        if path.is_dir() and (path / "__init__.py").is_file()
    }
    assert directories == set(CHECKS.names())


def test_check_implementations_do_not_import_file_or_image_libraries() -> None:
    checks_root = PACKAGE / "data" / "checks"
    forbidden = {"PIL", "numpy", "os", "pathlib", "cv2", "torch", "torchvision"}
    violations: list[str] = []
    for name in CHECKS.names():
        path = checks_root / name / "__init__.py"
        for module in _imported_modules(path):
            top = module.split(".")[0]
            if top in forbidden:
                violations.append(f"{path.relative_to(ROOT)} -> {module}")
    assert not violations, "\n".join(violations)


def _data_subpackage(path: Path) -> str | None:
    relative = path.relative_to(PACKAGE / "data")
    return relative.parts[0] if len(relative.parts) > 1 else None


def test_data_subpackages_use_only_public_package_boundaries() -> None:
    violations: list[str] = []
    data_root = PACKAGE / "data"
    for path in _python_files(data_root):
        current = _data_subpackage(path)
        for module in _imported_modules(path):
            parts = module.split(".")
            if len(parts) < 3 or parts[:2] != ["alzheimer_mri", "data"]:
                continue
            target = parts[2]
            if current is None or target == current:
                continue
            # A cross-subpackage import must target the public package, not
            # an internal module such as data.layouts.base.
            if len(parts) != 3:
                violations.append(f"{path.relative_to(ROOT)} -> {module}（跨子包必须走公开接口）")
    assert not violations, "\n".join(violations)
