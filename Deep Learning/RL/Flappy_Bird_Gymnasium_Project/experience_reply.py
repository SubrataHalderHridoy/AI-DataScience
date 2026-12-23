from collections import deque
import random


class ReplayMemory:
    """Experience Replay Buffer using a fixed-size FIFO queue."""

    def __init__(self, maxlen: int, seed: int | None = None):
        self.memory = deque(maxlen=maxlen)
        if seed is not None:
            random.seed(seed)

    def append(self, experience: tuple) -> None:
        self.memory.append(experience)

    def sample(self, batch_size: int) -> list:
        return random.sample(self.memory, batch_size)

    def __len__(self) -> int:
        return len(self.memory)
