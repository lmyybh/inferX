from abc import ABC
from inferx.config import EngineConfig


class BaseKVCache(ABC):
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.page_size = config.page_size
        self.num_pages = config.num_pages
