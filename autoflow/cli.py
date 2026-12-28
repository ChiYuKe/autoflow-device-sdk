"""Inspect projects offline or explicitly execute trusted scripts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .api import Supervisor, submit
from .config.loader import load_config
from .exceptions import AutomationError
from .runtime.instances import discover_runtime_instances
from .runtime.scripts import Script, read_script
from .sdk.testing import Replay
from .sdk.vision import Target


def _replay(root: Path, script: Script, inputs: dict[str, Any], source: Path) -> dict[str, Any]:
    from contextlib import redirect_stdout
    from .runtime.script_modules import script_imports
    frames = json.loads((root / source).read_text(encoding='utf-8-sig'))
    if not isinstance(frames, list) or not frames:
        raise ValueError('expected a nonempty array of named frames')
    observations: list[dict[Target, tuple[int, int]]] = []
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError('expected a frame object')
        points: dict[Target, tuple[int, int]] = {}
        for name, point in frame.items():
            if not isinstance(point, list) or len(point) != 2 or not all(type(n) is int for n in point):
                raise ValueError(f'invalid point for {name}')
            points[name] = (point[0], point[1])
        observations.append(points)
    game = Replay(observations, root=root, reference=script.resolution, timeout=script.timeout_seconds)
    try:
        namespace: dict[str, Any] = {'__name__': '__autoflow_replay__', '__file__': str(script.path), '__package__': 'scripts'}
        with redirect_stdout(sys.stderr), script_imports(script.scripts_root or root / 'scripts', script.modules):
            exec(compile(script.source, str(script.path), 'exec', dont_inherit=True), namespace)
            output = namespace['run'](game, **inputs)
        return {'status': 'succeeded', 'output': output, 'taps': game.taps, 'elapsed': game.elapsed}
    finally:
        game.close()



def _list(root: Path) -> list[str]:
    folder = root / 'scripts'
    if not folder.is_dir() or not folder.resolve().is_relative_to(root):
        raise ValueError('expected a scripts directory inside the project')
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob('*.py')
                  if not any(part.startswith(('_', '.')) for part in path.relative_to(folder).parts)
                  and path.is_file() and path.resolve().is_relative_to(folder.resolve()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='autoflow')
    parser.add_argument('--root', type=Path, default=Path.cwd(), help='project directory')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list-scripts', help='list public Python scripts without executing them')
    check = commands.add_parser('check', help='validate a script signature and JSON arguments')
    check.add_argument('script')
    check.add_argument('--inputs', default='{}', help='JSON object of parameter values')
    devices = commands.add_parser('devices', help='list configured devices without connecting')
    devices.add_argument('--discover', action='store_true', help='use configured runtime discovery')
    run = commands.add_parser('run', help='execute trusted Python on selected devices')
    run.add_argument('script')
    run.add_argument('--instance', action='append', required=True, help='repeat for multiple instances')
    run.add_argument('--inputs', default='{}')
    for command in (devices, run):
        command.add_argument('--config', type=Path, default=Path('config/config.json'))
    replay = commands.add_parser('replay', help='execute trusted code with simulated named frames')
    replay.add_argument('script')
    replay.add_argument('--frames', required=True, type=Path, help='JSON array of objects mapping names to [x,y]')
    replay.add_argument('--inputs', default='{}')
    args = parser.parse_args(argv)
    exit_code = 0
    try:
        root = args.root.resolve()
        result: dict[str, Any]
        if args.command == 'devices':
            config = load_config(root / args.config, devices_only=True)
            entries = discover_runtime_instances(config) if args.discover else config.instances
            result = {'devices': [{'id': item.id, 'backend': item.backend, 'enabled': item.enabled,
                                   'display_name': item.display_name} for item in entries]}
        elif args.command == 'list-scripts':
            result = {'scripts': _list(root)}
        else:
            values = json.loads(args.inputs)
            if not isinstance(values, dict):
                raise ValueError('--inputs must be a JSON object')
            if not (root / 'scripts').resolve().is_relative_to(root):
                raise ValueError('scripts directory outside project')
            script = read_script(root, args.script)
            inputs = script.inputs(values)
            if args.command == 'replay':
                try:
                    result = _replay(root, script, inputs, args.frames)
                except Exception as exc:
                    raise RuntimeError(f'replay failed: {exc}') from exc
            elif args.command == 'check':
                result = {'script': script.relative_name, 'defaults': script.defaults,
                          'inputs': inputs, 'resolution': script.resolution}
            else:
                config = load_config(root / args.config)
                if config.root_dir.resolve() != root:
                    raise ValueError('configuration project does not match --root')
                enabled = {item.id for item in config.instances if item.enabled}
                if len(set(args.instance)) != len(args.instance) or not set(args.instance) <= enabled:
                    raise ValueError('expected distinct enabled instance IDs')
                with Supervisor(config) as supervisor:
                    handle = submit(supervisor, script, args.instance, inputs)
                    try:
                        result = handle.wait()
                    except KeyboardInterrupt:
                        handle.cancel()
                        return 130
                exit_code = 0 if result.get('status') == 'succeeded' else 1
        print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    except (AutomationError, OSError, ValueError, SyntaxError, RuntimeError) as exc:
        print(json.dumps({'error': str(exc)}, ensure_ascii=True), file=sys.stderr)
        return 1
    return exit_code