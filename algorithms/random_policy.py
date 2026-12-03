"""Simple random baseline that obeys the same controller interface."""
from pathlib import Path
import random
from .base import Controller

class RandomController(Controller):
    def __init__(self, spaces, algorithm):
        self.spaces = spaces

    def act(self, agent_id, observation, explore=False):
        return random.randrange(self.spaces[agent_id][1])
    
    def save(self, directory: Path):
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / "random.txt").write_text("No learned weights required.\n")
        
    def load(self, directory: Path):
        pass
