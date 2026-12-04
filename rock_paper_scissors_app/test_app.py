"""Run with: python -m unittest -v"""

import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from game import CHOICES, computer_choice, decide

APP = str(Path(__file__).with_name("app.py"))


class RulesTest(unittest.TestCase):
    def test_all_nine_combinations(self):
        expected = {
            ("Rock", "Rock"): "tie",
            ("Rock", "Paper"): "lose",
            ("Rock", "Scissors"): "win",
            ("Paper", "Rock"): "win",
            ("Paper", "Paper"): "tie",
            ("Paper", "Scissors"): "lose",
            ("Scissors", "Rock"): "lose",
            ("Scissors", "Paper"): "win",
            ("Scissors", "Scissors"): "tie",
        }
        for (player, computer), result in expected.items():
            with self.subTest(player=player, computer=computer):
                self.assertEqual(decide(player, computer), result)

    def test_invalid_choice_is_rejected(self):
        with self.assertRaises(ValueError):
            decide("Lizard", "Rock")

    def test_computer_choice_is_valid(self):
        for _ in range(100):
            self.assertIn(computer_choice(), CHOICES)


class AppFlowTest(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(APP, default_timeout=30).run()

    def scores(self):
        return [metric.value for metric in self.app.metric]

    def click(self, key, computer):
        # random.choice is what computer_choice() uses, so this fixes its move.
        with patch("random.choice", return_value=computer):
            self.app.button(key=key).click().run()
        self.assertFalse(self.app.exception)

    def test_starts_empty(self):
        self.assertFalse(self.app.exception)
        self.assertEqual(self.scores(), ["0", "0", "0"])
        self.assertEqual(len(self.app.table), 0)

    def test_win_loss_and_tie_update_the_score(self):
        self.click("Rock", computer="Scissors")
        self.assertEqual(self.scores(), ["1", "0", "0"])
        self.click("Paper", computer="Scissors")
        self.assertEqual(self.scores(), ["1", "1", "0"])
        self.click("Scissors", computer="Scissors")
        self.assertEqual(self.scores(), ["1", "1", "1"])

    def test_history_keeps_last_five_newest_first(self):
        for _ in range(6):
            self.click("Rock", computer="Rock")
        self.click("Paper", computer="Rock")
        table = self.app.table[0].value
        self.assertEqual(len(table), 5)
        self.assertEqual(table.iloc[0]["You"], "Paper")

    def test_reset_clears_everything(self):
        self.click("Rock", computer="Scissors")
        next(b for b in self.app.button if b.label == "Reset game").click().run()
        self.assertEqual(self.scores(), ["0", "0", "0"])
        self.assertEqual(len(self.app.table), 0)


if __name__ == "__main__":
    unittest.main()
