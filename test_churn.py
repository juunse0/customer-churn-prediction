import unittest
import numpy as np
from churn import demo, evaluate, expected_hits


class ChurnTests(unittest.TestCase):
    def test_boundary_tie(self):
        y = np.array([1, 1, 0, 0])
        p = np.array([.9, .6, .6, .1])
        self.assertEqual(expected_hits(y, p, 2), 1.5)

    def test_budgets_and_random_selection(self):
        df = demo()
        scores = evaluate(df)
        self.assertEqual(scores.groupby('model').contacts.sum().tolist(), [100]*3)
        random = scores[scores.model == 'Base rate']
        self.assertAlmostEqual(random.hits.sum(), df.cancelled_next_month.sum() / 5)

    def test_invalid_rate(self):
        df = demo()
        df.loc[0, 'email_click_rate'] = 101
        with self.assertRaises(ValueError):
            evaluate(df)

    def test_unrelated_columns_excluded(self):
        df = demo()
        self.assertTrue(evaluate(df).equals(evaluate(df.assign(leak=df.cancelled_next_month))))


if __name__ == '__main__':
    unittest.main()
