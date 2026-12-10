"""Исправленная сортировка с гарантией O(n log n) в худшем случае."""


def merge_sort(data: list[int]) -> list[int]:
    """Стабильная итеративная сортировка слиянием, память O(n)."""
    source = list(data)
    n = len(source)
    target = [0] * n
    width = 1
    while width < n:
        for start in range(0, n, 2 * width):
            middle = min(start + width, n)
            end = min(start + 2 * width, n)
            left, right = start, middle
            for index in range(start, end):
                if left < middle and (right == end or source[left] <= source[right]):
                    target[index] = source[left]
                    left += 1
                else:
                    target[index] = source[right]
                    right += 1
        source, target = target, source
        width *= 2
    return source
