import unittest

from scripts.verify_claims import paired_changes


class PairedChanges(unittest.TestCase):
    def test_opposite_changes_cancel(self):
        left = [{"idx": i, "correct": bool(i)} for i in range(2)]
        right = [dict(row, correct=not row["correct"]) for row in left]
        self.assertEqual(paired_changes(left, right, verify_hash=False), (1, 1, 0))

    def test_incompatible_pairs(self):
        row = dict(idx=0, correct=False, query_sha256="a" * 64)
        for other in (
            [],
            [dict(row, idx=1)],
            [dict(row, correct=1)],
            [dict(row, query_sha256="b" * 64)],
            [dict(idx=0, correct=False)],
        ):
            with self.subTest(other=other), self.assertRaises(ValueError):
                paired_changes([row], other, verify_hash=True)
