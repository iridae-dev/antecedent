"""A path-prefix rewrite is the assurance directory move; any other byte is not."""

import unittest

import path_rebind


class PrefixRewrite(unittest.TestCase):
    def test_prefix_only_rewrite_is_accepted_and_a_byte_beside_it_is_not(self):
        old = 'reference = "provenance/estimate.matching.toml"\n'
        moved = path_rebind.rewrite_text(old)
        self.assertTrue(path_rebind.prefix_only(old, moved))
        self.assertFalse(path_rebind.prefix_only(old, moved.replace("matching", "changed")))


if __name__ == "__main__":
    unittest.main()
