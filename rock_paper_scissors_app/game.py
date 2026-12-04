"""Rock Paper Scissors rules, kept separate from the UI so they are easy to test."""

import random

CHOICES = {"Rock": "✊", "Paper": "✋", "Scissors": "✌️"}

# Each key beats its value.
BEATS = {"Rock": "Scissors", "Paper": "Rock", "Scissors": "Paper"}


def computer_choice():
    return random.choice(list(CHOICES))


def decide(player, computer):
    """Return "win", "lose" or "tie" from the player's point of view."""
    if player not in CHOICES or computer not in CHOICES:
        raise ValueError(f"Choices must be one of {list(CHOICES)}")
    if player == computer:
        return "tie"
    return "win" if BEATS[player] == computer else "lose"
