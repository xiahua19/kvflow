"""``kvflow.keys`` must agree with the C++ key derivation byte for byte.

The Python mirror exists so an adapter can label pages itself; if the two ever
drift, a scheduler would reason about pages the engine does not have. These
tests derive the same chains on both sides for a spread of namespaces, prompt
lengths and page sizes.
"""

from __future__ import annotations

import random
import unittest

from _support import CHUNK, Engine, TempDirCase, make_config, tokens_for

from kvflow import keys


class KeyDerivationTest(TempDirCase):
    def test_matches_cpp_for_many_prompts(self):
        eng = self.engine()
        rng = random.Random(20240611)
        for _ in range(60):
            n = rng.randrange(0, 6 * CHUNK + 1)
            toks = tokens_for(rng.randrange(1 << 20), n)
            self.assertEqual(keys.derive_chain(toks, CHUNK, "kvflow-tests"),
                             eng.derive_keys(toks))

    def test_matches_cpp_for_many_namespaces(self):
        rng = random.Random(77)
        for length in range(0, 40):
            ns = "".join(chr(97 + rng.randrange(26)) for _ in range(length))
            eng = Engine(make_config(namespace=ns))
            self.addCleanup(eng.close)
            toks = tokens_for(4242, 3 * CHUNK + 5)
            self.assertEqual(keys.derive_chain(toks, CHUNK, ns), eng.derive_keys(toks),
                             "namespace of %d bytes" % length)

    def test_namespace_changes_every_key(self):
        toks = tokens_for(9, 2 * CHUNK)
        a = keys.derive_chain(toks, CHUNK, "model-a")
        b = keys.derive_chain(toks, CHUNK, "model-b")
        self.assertEqual(len(a), 2)
        self.assertTrue(set(a).isdisjoint(set(b)))

    def test_only_complete_pages_are_keyed(self):
        toks = tokens_for(3, 2 * CHUNK + CHUNK - 1)
        self.assertEqual(len(keys.derive_chain(toks, CHUNK, "ns")), 2)
        self.assertEqual(len(keys.derive_chain(toks[:2 * CHUNK], CHUNK, "ns")), 2)
        self.assertEqual(keys.derive_chain(toks[:CHUNK - 1], CHUNK, "ns"), [])

    def test_longer_prompt_extends_the_chain(self):
        toks = tokens_for(11, 5 * CHUNK)
        full = keys.derive_chain(toks, CHUNK, "ns")
        for pages in range(1, 6):
            self.assertEqual(keys.derive_chain(toks[:pages * CHUNK], CHUNK, "ns"), full[:pages])

    def test_chain_depends_on_order_and_content(self):
        base = tokens_for(21, 2 * CHUNK)
        swapped = list(base)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        self.assertNotEqual(keys.derive_chain(base, CHUNK, "ns"),
                            keys.derive_chain(swapped, CHUNK, "ns"))
        shifted = [t + 1 for t in base]
        self.assertNotEqual(keys.derive_chain(base, CHUNK, "ns"),
                            keys.derive_chain(shifted, CHUNK, "ns"))

    def test_page_size_zero_is_not_an_error(self):
        self.assertEqual(keys.derive_chain(tokens_for(1, 64), 0, "ns"), [])

    def test_keys_are_32_lowercase_hex_chars(self):
        for key in keys.derive_chain(tokens_for(5, 4 * CHUNK), CHUNK, "ns"):
            self.assertEqual(len(key), 32)
            self.assertTrue(all(c in "0123456789abcdef" for c in key))

    def test_hex_round_trip(self):
        for key in keys.derive_chain(tokens_for(6, 3 * CHUNK), CHUNK, "ns"):
            self.assertEqual(keys.key_to_hex(keys.key_from_hex(key)), key)
        self.assertEqual(keys.key_from_hex("nope"), keys.ZERO_KEY)
        self.assertEqual(keys.key_from_hex("zz" * 16), keys.ZERO_KEY)

    def test_mixers_are_stable(self):
        # Pinned values: a change here silently invalidates every cached page.
        self.assertEqual(keys.mix_a(0), 0)
        self.assertEqual(keys.mix_a(1), 0xB456BCFC34C2CB2C)
        self.assertEqual(keys.mix_b(0), 0xE220A8397B1DCDAF)
        self.assertEqual(keys.rotl64(1, 63), 1 << 63)


if __name__ == "__main__":
    unittest.main()
