"""RFC 6901 JSON Pointers and leaf enumeration over resolved specs.

Keys may contain dots (target names such as "prop.bar.z"), so paths are JSON
Pointers, never dotted strings.
"""

ATOMIC_KEYS = frozenset({"v", "min", "max"})


def escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def unescape(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def join(parent: str, token) -> str:
    return f"{parent}/{escape(str(token))}"


def split(ptr: str) -> list[str]:
    if ptr == "":
        return []
    if not ptr.startswith("/"):
        raise ValueError(f"not a JSON pointer: {ptr!r}")
    return [unescape(t) for t in ptr[1:].split("/")]


def is_atomic(value) -> bool:
    """Values merged as a whole: scalars, arrays and quantity/target objects."""
    if isinstance(value, dict):
        return bool(ATOMIC_KEYS & value.keys())
    return True


def leaves(doc, prefix: str = ""):
    """Yield (pointer, value) for every scalar leaf, descending into arrays and objects."""
    if isinstance(doc, dict):
        if not doc:
            yield prefix, doc
        for k, v in doc.items():
            yield from leaves(v, join(prefix, k))
    elif isinstance(doc, list):
        if not doc:
            yield prefix, doc
        for i, v in enumerate(doc):
            yield from leaves(v, join(prefix, i))
    else:
        yield prefix, doc


def is_under(ptr: str, prefix: str) -> bool:
    return ptr == prefix or ptr.startswith(prefix + "/")
