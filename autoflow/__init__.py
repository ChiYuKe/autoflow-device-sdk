"""Portable automation SDK. Device and OCR services are provided by the caller."""

from .devices.coordinates import CoordinateMapper, Rect
from .devices.protocol import DeviceBackend, DeviceFrame
from .sdk import CancelledError, Frame, Game, Image, Match, RecoveryError, ScreenTimeout, ScriptTimeoutError, Target
from .api import Replay, RunHandle, Supervisor, read_script, submit
from .config.loader import load_config
from .config.model import AppConfig, InstanceConfig
from .project import ProjectPaths
from .runtime.scripts import Script, multi_instance
from .sdk.barrier import sync
from .vision.ocr import OcrResult

from .connection import connect_device

__all__ = [
    "connect_device", "multi_instance",
    "Replay", "RunHandle", "Supervisor", "read_script", "submit", "load_config", "AppConfig",
    "InstanceConfig", "ProjectPaths", "Script", "sync",
    "CoordinateMapper", "Rect", "DeviceBackend", "DeviceFrame", "Game", "Frame", "Image",
    "Match", "OcrResult", "Target", "ScreenTimeout", "RecoveryError", "CancelledError", "ScriptTimeoutError",
]
