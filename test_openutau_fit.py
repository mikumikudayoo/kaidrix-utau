"""The headless renderer must place notes the way OpenUtau does (UPhoneme.ValidateOverlap)."""

import unittest

from synthesis import fit_preutterance


class FitTests(unittest.TestCase):
    def test_first_note_keeps_its_timing(self):
        self.assertEqual(fit_preutterance(200, 13, None, 0), (200, 13))

    def test_adjacent_short_note_gives_up_at_most_half(self):
        # 200 ms of /z/ before a 214 ms note: preutterance minus overlap may use 107 ms.
        pre, ovl = fit_preutterance(209, 13.4, 214.3, 0)
        self.assertAlmostEqual(pre - ovl, 107.15, places=2)
        self.assertLess(pre, 209)

    def test_ninety_percent_cap(self):
        pre, ovl = fit_preutterance(100, 99, 100, 0)
        self.assertAlmostEqual(pre, 90)
        self.assertAlmostEqual(ovl, 89)

    def test_rest_caps_preutterance(self):
        self.assertEqual(fit_preutterance(150, 20, 500, 60), (60, 8.0))
        self.assertEqual(fit_preutterance(50, 20, 500, 60), (50, 20))


if __name__ == "__main__":
    unittest.main()
