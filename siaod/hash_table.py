"""Хеш-таблица с методом цепочек и удвоением ёмкости."""

from collections.abc import Callable, Iterator
from typing import Generic, TypeVar

Key = TypeVar("Key")
Value = TypeVar("Value")
Default = TypeVar("Default")


class HashTable(Generic[Key, Value]):
    def __init__(self, hash_key: Callable[[Key], int], capacity: int = 8):
        if capacity < 1:
            raise ValueError("Ёмкость должна быть положительной")
        self.hash_key = hash_key
        self.buckets: list[list[tuple[Key, Value]]] = [[] for _ in range(capacity)]
        self.size = 0

    def _index(self, key: Key) -> int:
        return self.hash_key(key) % len(self.buckets)

    def get(self, key: Key, default: Default = None) -> Value | Default:
        for stored, value in self.buckets[self._index(key)]:
            if stored == key:
                return value
        return default

    def put(self, key: Key, value: Value) -> None:
        chain = self.buckets[self._index(key)]
        for index, (stored, _) in enumerate(chain):
            if stored == key:
                chain[index] = (key, value)
                return
        chain.append((key, value))
        self.size += 1
        if self.size * 4 > len(self.buckets) * 3:
            old_buckets = self.buckets
            self.buckets = [[] for _ in range(2 * len(old_buckets))]
            for old_chain in old_buckets:
                for pair in old_chain:
                    self.buckets[self._index(pair[0])].append(pair)

    def items(self) -> Iterator[tuple[Key, Value]]:
        for chain in self.buckets:
            yield from chain

    def check_invariant(self) -> None:
        assert self.size == sum(len(chain) for chain in self.buckets)
        for index, chain in enumerate(self.buckets):
            assert all(self._index(key) == index for key, _ in chain)
