"""Узел, итеративная вставка и поиск из ЛР 5."""


class Node:
    """Узел BST: ключ и ссылки на левое и правое поддеревья."""

    __slots__ = ("key", "left", "right")

    def __init__(self, key: int) -> None:
        self.key = key
        self.left: Node | None = None
        self.right: Node | None = None


class BST:
    """Бинарное дерево поиска без дубликатов ключей.

    Инвариант: все ключи слева меньше key, а справа больше. Операции
    поиска/вставки/удаления имеют O(h), где h — высота дерева.
    """

    def __init__(self) -> None:
        self.root: Node | None = None

    def insert(self, key: int) -> None:
        """Вставка ключа; повторная вставка существующего ключа игнорируется."""
        if self.root is None:
            self.root = Node(key)
            return
        current = self.root
        while True:
            if key == current.key:
                return
            side = "left" if key < current.key else "right"
            child = getattr(current, side)
            if child is None:
                setattr(current, side, Node(key))
                return
            current = child

    def search(self, key: int) -> bool:
        """Возвращает True, если ключ есть в дереве."""
        current = self.root
        while current is not None:
            if key == current.key:
                return True
            current = current.left if key < current.key else current.right
        return False
