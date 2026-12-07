from inferx.cache.base import BaseKVCache


class CacheManager:
    def __init__(self, kv_cache: BaseKVCache) -> None:
        self.cache = kv_cache
        self.slots = list(range(self.cache.num_pages))

    @property
    def free_pages(self) -> int:
        return len(self.slots)

    def allocate(self, num_tokens: int) -> list[int] | None:
        if num_tokens < 0:
            raise ValueError("num_tokens must be nonnegative")

        num_pages = (num_tokens + self.cache.page_size - 1) // self.cache.page_size

        if num_pages > self.free_pages:
            return None

        if num_pages == 0:
            return []

        page_ids = self.slots[-num_pages:]
        del self.slots[-num_pages:]

        return page_ids

    def free(self, page_ids: list[int]) -> None:
        self.slots.extend(page_ids)
