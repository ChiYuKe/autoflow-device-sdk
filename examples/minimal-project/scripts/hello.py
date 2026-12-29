"""Check that a project can load its own helper and the installed SDK."""

from autoflow import Game
from scripts._messages import greeting


def run(game: Game, name: str = "AutoFlow", count: int = 1) -> list[str]:
    if not 1 <= count <= 10:
        raise ValueError("count must be between 1 and 10")
    messages = []
    for index in range(count):
        game.check()
        message = greeting(name, index + 1)
        game.log(message)
        messages.append(message)
    return messages
