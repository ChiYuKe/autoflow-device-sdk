"""Read trusted script signatures without importing user code in the UI or supervisor."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, TypeVar

from ..defaults import DEFAULT_REFERENCE
from ..exceptions import CancelledError, ConfigError, ScriptTimeoutError
from ..sdk import Game, RecoveryError, ScreenTimeout
from .records import RunStatus
from .script_modules import LocalModule, capture_modules, script_imports


MAX_SOURCE_BYTES = 2 * 1024 * 1024
MAX_SAFE_INTEGER = (1 << 53) - 1

_Entry = TypeVar("_Entry", bound=Callable[..., Any])


def multi_instance(*, independent: bool) -> Callable[[_Entry], _Entry]:
    """设置多开任务中某个实例报错时，其他实例是否继续运行。

    - independent=True：独立任务。只停报错实例，其余继续，汇总保留失败记录。
    - independent=False：组队任务。同组实例一起停止。省略装饰器时也采用此策略。

    写在 def run 上方。调度器在启动前读取源码，只接受字面量 True 或 False。
    """
    # The supervisor reads the decorator before dispatch. Preserve the original signature.
    return lambda entry: entry


def _independent_instances(tree: ast.Module, fn: ast.FunctionDef) -> bool:
    names = {"multi_instance"}
    modules = {"autoflow"}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "autoflow":
            names.update(a.asname or a.name for a in node.names if a.name == "multi_instance")
        elif isinstance(node, ast.Import):
            modules.update(a.asname or a.name for a in node.names if a.name == "autoflow")
    mode = None
    for decorator in fn.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if not ((isinstance(target, ast.Name) and target.id in names) or
                (isinstance(target, ast.Attribute) and target.attr == "multi_instance"
                 and isinstance(target.value, ast.Name) and target.value.id in modules)):
            continue
        if mode is not None:
            raise InvalidEntry("run 只能声明一次 multi_instance", decorator)
        if (not isinstance(decorator, ast.Call) or decorator.args or len(decorator.keywords) != 1
                or decorator.keywords[0].arg != "independent"
                or not isinstance(decorator.keywords[0].value, ast.Constant)
                or type(decorator.keywords[0].value.value) is not bool):
            raise InvalidEntry("请使用 @multi_instance(independent=True) 或 @multi_instance(independent=False)", decorator)
        mode = decorator.keywords[0].value.value
    return mode is True


class InvalidEntry(ConfigError):
    def __init__(self, message: str, node: ast.AST) -> None:
        super().__init__(message)
        self.line = getattr(node, "lineno", 1)
        self.column = 1


@dataclass(frozen=True)
class Script:
    path: Path
    source: bytes
    file_hash: str
    defaults: dict[str, Any]
    description: str
    resolution: tuple[int, int] = DEFAULT_REFERENCE
    timeout_seconds: float = 21600
    modules: tuple[LocalModule, ...] = ()
    scripts_root: Path | None = None
    independent_instances: bool = False
    choices: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def relative_name(self) -> str:
        if self.scripts_root is not None and self.path.is_relative_to(self.scripts_root):
            return self.path.relative_to(self.scripts_root).as_posix()
        return self.path.name

    def inputs(self, overrides: dict[str, Any]) -> dict[str, Any]:
        values = dict(self.defaults)
        for name, value in overrides.items():
            # JSON transports cannot distinguish 2.0 from 2.
            if type(value) is int and type(self.defaults.get(name)) is float:
                try:
                    value = float(value)
                except OverflowError as exc:
                    raise ConfigError(f"参数须为有限数 {name}") from exc
            if name not in self.defaults or type(value) is not type(self.defaults[name]):
                raise ConfigError(f"{self.path.name} 参数名或类型错误 {name}")
            if name in self.choices and value not in self.choices[name]:
                raise ConfigError(f"{self.path.name} 参数 {name} 不在可选项中")
            if type(value) is int and abs(value) > MAX_SAFE_INTEGER:
                raise ConfigError(f"参数 {name} 超出安全整数范围 ±{MAX_SAFE_INTEGER}")
            if isinstance(value, float) and not math.isfinite(value):
                raise ConfigError(f"参数须为有限数 {name}")
            values[name] = value
        return values

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.relative_name, "hash": self.file_hash, "description": self.description,
            "defaults": self.defaults, "types": {k: type(v).__name__ for k, v in self.defaults.items()},
            "choices": {k: list(v) for k, v in self.choices.items()},
        }


@dataclass(frozen=True)
class ScriptJob:
    id: str
    script: Script
    instance: str
    inputs: dict[str, Any]
    index: int = 0
    count: int = 1
    group_id: str = ""


def _validate_segment(segment: str, *, allow_file: bool = False) -> None:
    stem = segment.removesuffix(".py") if allow_file else segment
    if (not stem or not stem[0].isalnum()
            or not all(char.isalnum() or char in "_ -" for char in stem)
            or stem.upper() in {"CON", "AUX", "PRN", "NUL"}
            or (stem[:3].upper() in ("COM", "LPT") and stem[3:] in tuple("123456789"))):
        raise ConfigError("请选择 scripts 目录下的本地 Python 脚本文件名")


def script_path(root: Path, name: str) -> Path:
    """Use the same local entry names (with optional subfolders) for discovery, authoring and execution."""
    if (not isinstance(name, str) or not name.endswith(".py") or "\\" in name
            or name.startswith("/") or name.endswith("/")):
        raise ConfigError("请选择 scripts 目录下的本地 Python 脚本文件名")
    parts = name.split("/")
    for folder in parts[:-1]:
        _validate_segment(folder, allow_file=False)
    _validate_segment(parts[-1], allow_file=True)
    directory = root.resolve() / "scripts"
    if directory.is_symlink():
        raise ConfigError(f"脚本目录和文件不能是链接 {name}")
    current = directory
    for part in parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise ConfigError(f"脚本目录和文件不能是链接 {name}")
    path = directory.joinpath(*parts)
    if path.is_symlink() or path.resolve() != path:
        raise ConfigError(f"脚本目录和文件不能是链接 {name}")
    return path


def read_source(root: Path, name: str) -> tuple[Path, bytes]:
    path = script_path(root, name)
    try:
        with path.open("rb") as stream:
            source = stream.read(MAX_SOURCE_BYTES + 1)
    except OSError as exc:
        raise ConfigError(f"{name}: {exc}") from exc
    if len(source) > MAX_SOURCE_BYTES:
        raise ConfigError(f"{name} 文件超过 2 MB")
    return path, source


def read_script(root: Path, name: str, *, include_modules: bool = True) -> Script:
    path, source = read_source(root, name)
    return parse_script(path, source, include_modules=include_modules, scripts_root=root.resolve() / "scripts")


def parse_script(path: Path, source: bytes, *, include_modules: bool = False, scripts_root: Path | None = None) -> Script:
    """Parse editor buffers and files identically, without importing or running them."""
    name = path.name
    if len(source) > MAX_SOURCE_BYTES:
        raise ConfigError(f"{name} 文件超过 2 MB")
    try:
        text = source.decode("utf-8-sig")
        tree = ast.parse(text, str(path))
        compile(tree, str(path), "exec")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ConfigError(f"{name}: {exc}") from exc
    entries = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "run"]
    if len(entries) != 1 or isinstance(entries[0], ast.AsyncFunctionDef):
        raise InvalidEntry(f"{name} 需要一个同步入口 def run(game, ...)", entries[-1] if entries else tree)
    fn = entries[0]
    args = fn.args
    if not args.args or args.args[0].arg != "game" or args.posonlyargs or args.kwarg or args.vararg or len(args.defaults) != len(args.args) - 1:
        raise InvalidEntry(f"{name} 参数需写成 def run(game, 轮数=1)", fn)
    defaults = {}
    choices: dict[str, tuple[str, ...]] = {}
    for param, expr in zip(args.args[1:] + args.kwonlyargs, args.defaults + args.kw_defaults, strict=True):
        annotation = param.annotation
        if isinstance(annotation, ast.Subscript) and isinstance(annotation.value, ast.Name) and annotation.value.id == "Literal":
            literals = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
            parsed = tuple(ast.literal_eval(item) for item in literals)
            if not parsed or not all(type(item) is str for item in parsed):
                raise InvalidEntry(f"{name} 参数 Literal 选项必须是字符串", param)
            choices[param.arg] = parsed
        try:
            value = ast.literal_eval(expr) if expr else None
        except (ValueError, TypeError):
            value = None
        if type(value) not in (str, int, float, bool) or (isinstance(value, float) and not math.isfinite(value)):
            raise InvalidEntry(f"{name} 参数 {param.arg} 需要字符串、布尔或数字常量默认值", param)
        if type(value) is int and abs(value) > MAX_SAFE_INTEGER:
            raise InvalidEntry(f"{name} 参数 {param.arg} 超出安全整数范围 ±{MAX_SAFE_INTEGER}", expr or param)
        defaults[param.arg] = value
        if param.arg in choices and value not in choices[param.arg]:
            raise InvalidEntry(f"{name} 参数 {param.arg} 默认值必须在 Literal 选项中", param)
    base_root = scripts_root or path.parent
    return Script(
        path, source, hashlib.sha256(source).hexdigest(), defaults,
        ast.get_docstring(fn) or ast.get_docstring(tree) or "",
        modules=capture_modules(path, tree, base_root) if include_modules else (),
        scripts_root=base_root,
        independent_instances=_independent_instances(tree, fn),
        choices=choices,
    )


@dataclass
class ScriptResult:
    status: RunStatus
    output: Any = None
    error: str | None = None
    error_category: str | None = None
    error_location: dict[str, Any] | None = None


def error_location(script: Script, exc: BaseException) -> dict[str, Any] | None:
    """Report the innermost user frame, including exceptions outside game.step()."""
    root = script.scripts_root or script.path.parent
    if isinstance(exc, SyntaxError) and exc.filename and exc.lineno:
        location = Path(exc.filename)
        if location.is_relative_to(root):
            return {"file": "scripts/" + location.relative_to(root).as_posix(), "line": exc.lineno}
    source = None
    for frame, line in traceback.walk_tb(exc.__traceback__):
        location = Path(frame.f_code.co_filename)
        if location.is_relative_to(root):
            source = {"file": "scripts/" + location.relative_to(root).as_posix(),
                      "line": line, "function": frame.f_code.co_name}
    return source


def invoke(script: Script, game: Game, overrides: dict[str, Any]) -> Any:
    """Run the same validated source snapshot on either the live or replay SDK."""
    inputs = script.inputs(overrides)
    module = ModuleType(f"_script_{script.file_hash}")
    module.__file__ = str(script.path)
    module.__package__ = "scripts"
    sys.modules[module.__name__] = module
    try:
        game.check()
        with script_imports(script.scripts_root or script.path.parent, script.modules):
            exec(compile(script.source.decode("utf-8-sig"), str(script.path), "exec", dont_inherit=True), module.__dict__)
            output = module.run(game, **inputs)
            game.check()
            json.dumps(output, allow_nan=False)
            return output
    finally:
        sys.modules.pop(module.__name__, None)


def execute_script(script: Script, job: ScriptJob, context: Any, on_step: Callable[..., None], on_start: Callable[..., None]) -> ScriptResult:
    game = Game(context, index=job.index, count=job.count, timeout=script.timeout_seconds, on_step=on_step, on_start=on_start)
    try:
        return ScriptResult(RunStatus.SUCCEEDED, invoke(script, game, job.inputs))
    except CancelledError as exc:
        return ScriptResult(RunStatus.CANCELLED, error=str(exc), error_category="cancelled")
    except (Exception, SystemExit) as exc:
        category = "script"
        if isinstance(exc, ScreenTimeout):
            category = "not_matched"
        elif isinstance(exc, RecoveryError):
            category = "recovery_limit"
        elif isinstance(exc, ScriptTimeoutError):
            category = "script_timeout"
        else:
            category = getattr(getattr(exc, "category", None), "value", category)
        return ScriptResult(RunStatus.FAILED, error=traceback.format_exc(limit=-8), error_category=category,
                            error_location=error_location(script, exc))
