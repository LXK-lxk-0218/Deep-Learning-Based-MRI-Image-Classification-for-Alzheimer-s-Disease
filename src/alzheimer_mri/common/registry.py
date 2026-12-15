"""A deliberately small key/value registry."""

from __future__ import annotations

from collections.abc import Iterator


class Registry[T]:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str, item: T) -> T:
        if name in self._items:
            raise ValueError(f"{self.kind} {name!r} 已经注册")
        self._items[name] = item
        return item

    def get(self, name: str) -> T:
        if name not in self._items:
            choices = ", ".join(self.names())
            raise KeyError(f"未知的 {self.kind} {name!r}（已注册：{choices}）")
        return self._items[name]

    def names(self) -> list[str]:
        return sorted(self._items)

    def items(self) -> Iterator[tuple[str, T]]:
        return iter(sorted(self._items.items()))

    def __contains__(self, name: str) -> bool:
        return name in self._items
