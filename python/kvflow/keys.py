"""Pure-Python mirror of the page-key derivation in ``src/hash.cpp``.

The C++ side is the source of truth; this module exists so an adapter can
label pages itself (for logging, for a scheduler that wants to know which
pages a prompt would occupy before the engine has seen it) and so the two
implementations can be cross-checked byte for byte. ``tests/test_keys.py``
compares the two on every prompt it generates.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

MASK = (1 << 64) - 1
ZERO_KEY = (0, 0)


def mix_a(x: int) -> int:
    """Murmur3 finalizer."""
    x &= MASK
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & MASK
    x ^= x >> 33
    x = (x * 0xC4CEB9FE1A85EC53) & MASK
    x ^= x >> 33
    return x


def mix_b(x: int) -> int:
    """SplitMix64 finalizer."""
    x = (x + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def rotl64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & MASK


def hash_namespace(ns: str) -> Tuple[int, int]:
    data = ns.encode("utf-8")
    a = 0x243F6A8885A308D3
    b = 0x13198A2E03707344
    i = 0
    while i + 8 <= len(data):
        w = int.from_bytes(data[i:i + 8], "little")
        a = mix_a(a ^ w)
        b = mix_b((b + w) & MASK)
        i += 8
    if i < len(data):
        w = int.from_bytes(data[i:], "little")
        a = mix_a(a ^ w)
        b = mix_b((b + w) & MASK)
    a = mix_a(a ^ len(data))
    b = mix_b(b ^ a)
    return a, b


def derive_key(ns: Tuple[int, int], parent: Tuple[int, int], tokens: Sequence[int]) -> Tuple[int, int]:
    """Key of one page: H(namespace, parent key, tokens of the page)."""
    a = mix_a(ns[0] ^ parent[0])
    b = mix_b(ns[1] ^ parent[1])
    a = mix_a((a + parent[1]) & MASK)
    b = mix_b(b ^ parent[0])

    n = len(tokens)
    i = 0
    while i + 2 <= n:
        w = (tokens[i] & 0xFFFFFFFF) | ((tokens[i + 1] & 0xFFFFFFFF) << 32)
        a = mix_a(a ^ w)
        b = mix_b((b + w + a) & MASK)
        i += 2
    if i < n:
        w = tokens[i] & 0xFFFFFFFF
        a = mix_a(a ^ w)
        b = mix_b((b + w + a) & MASK)

    lo = mix_a(a ^ ((n * 0x9E3779B97F4A7C15) & MASK))
    hi = mix_b(b ^ rotl64(lo, 29) ^ ((n << 32) & MASK))
    return lo, hi


def key_to_hex(key: Tuple[int, int]) -> str:
    lo, hi = key
    return "%016x%016x" % (hi, lo)


def key_from_hex(hex_str: str) -> Tuple[int, int]:
    if len(hex_str) != 32:
        return ZERO_KEY
    try:
        hi = int(hex_str[:16], 16)
        lo = int(hex_str[16:], 16)
    except ValueError:
        return ZERO_KEY
    return lo, hi


def derive_chain(tokens: Iterable[int], page_tokens: int, ns: str) -> List[str]:
    """Hex keys of every complete page, root first.

    A partial tail is never keyed: its KV depends on tokens that are not part
    of a reusable page boundary.
    """
    if page_tokens <= 0:
        return []
    toks = list(tokens)
    nsh = hash_namespace(ns)
    parent = ZERO_KEY
    out = []
    for p in range(len(toks) // page_tokens):
        page = toks[p * page_tokens:(p + 1) * page_tokens]
        parent = derive_key(nsh, parent, page)
        out.append(key_to_hex(parent))
    return out
