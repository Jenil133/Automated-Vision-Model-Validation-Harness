from ..registry import Registry

# Graders: (expected: str, actual: str) -> bool. Defined BEFORE the builtin import —
# that ordering is load-bearing (builtin registers into this registry at import).
GRADERS: Registry = Registry("grader")


def grade(expected: str, actual: str, mode: str) -> bool:
    return GRADERS.get(mode)(expected, actual)


from . import builtin  # noqa: E402,F401  side-effect registration
