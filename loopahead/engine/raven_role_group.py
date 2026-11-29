"""CPU-only grouping of consecutive Raven roles, never across a readout."""


def core_plan_groups(plan, stride):
    if stride < 1:
        raise ValueError("role grouping requires positive K")
    index = 0
    while index < len(plan):
        candidate = plan[index:index + stride]
        grouped = len(candidate) == stride and all(
            item[0] == candidate[0][0] + offset and item[1] == candidate[0][1]
            and item[3] and item[3][0][0] == "core"
            and (offset == stride - 1 or len(item[3]) == 1)
            for offset, item in enumerate(candidate))
        count = stride if grouped else 1
        yield tuple(plan[index:index + count])
        index += count
