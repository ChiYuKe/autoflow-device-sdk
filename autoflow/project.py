"""Project-relative resource paths independent of the installed package location."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .config.model import AppConfig


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    config: Path
    logs: Path
    artifacts: Path

    def __post_init__(self) -> None:
        # Anchor once, before a caller changes cwd or spawns a worker.
        root = self.root.resolve()
        object.__setattr__(self, 'root', root)
        object.__setattr__(self, 'config', root / self.config)
        object.__setattr__(self, 'logs', root / self.logs)
        object.__setattr__(self, 'artifacts', root / self.artifacts)

    @classmethod
    def from_config(cls, config: AppConfig) -> ProjectPaths:
        return cls(config.root_dir, config.config_path, config.log_dir, config.artifact_dir)

    def resource(self, relative: str | Path) -> Path:
        path = Path(relative)
        if path.anchor or '..' in path.parts:
            raise ValueError(f'expected a project-relative path: {relative}')
        resolved = (self.root / path).resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError(f'resource outside project root: {relative}')
        return resolved

    @property
    def scripts(self) -> Path:
        return self.resource('scripts')

    @property
    def assets(self) -> Path:
        return self.resource('assets')

    @property
    def screens(self) -> Path:
        return self.resource('assets/screens')

    @property
    def templates(self) -> Path:
        return self.resource('assets/templates')

    @property
    def models(self) -> Path:
        """Project models, independent of the installed framework."""
        return self.resource('models')

    @property
    def cache(self) -> Path:
        """Project-local cache; shared device locks must not live here."""
        return self.resource('.cache/autoflow')

    def model_file(self, name: str | Path) -> Path:
        return self._child(self.models, name)

    def cache_file(self, name: str | Path) -> Path:
        return self._child(self.cache, name)

    def _child(self, directory: Path, name: str | Path) -> Path:
        relative = Path(name)
        if relative.anchor or not relative.parts or '..' in relative.parts:
            raise ValueError(f'invalid relative file name: {name}')
        result = self.resource(directory.relative_to(self.root) / relative)
        if result == directory or not result.is_relative_to(directory):
            raise ValueError(f'file outside resource directory: {name}')
        return result


def normalize_project_config(config: AppConfig) -> AppConfig:
    """Anchor relative runtime paths before creating logs, stores or child processes."""
    if not isinstance(config, AppConfig):
        # Service-only adapters may have no project root or runtime paths.
        return config
    if all(path.is_absolute() for path in (config.root_dir, config.config_path, config.log_dir, config.artifact_dir)):
        return config
    paths = ProjectPaths.from_config(config)
    return replace(config, root_dir=paths.root, config_path=paths.config,
                   log_dir=paths.logs, artifact_dir=paths.artifacts)
