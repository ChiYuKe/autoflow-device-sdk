"""Run this file with an interpreter that has autoflow-device-sdk installed."""

from pathlib import Path

from autoflow import Replay, read_script
from autoflow.runtime.scripts import invoke


def main() -> None:
    root = Path(__file__).resolve().parent
    script = read_script(root, "hello.py")
    inputs = script.inputs({"name": "Studio", "count": 2})
    messages = invoke(script, Replay([{}], root=root), inputs)
    if messages != ["Hello, Studio! #1", "Hello, Studio! #2"]:
        raise RuntimeError(f"Unexpected result: {messages!r}")
    print(*messages, sep="\n")


if __name__ == "__main__":
    main()
