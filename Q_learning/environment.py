"""
environment.py
---------------
Simulates a smart-home battery operating against a stochastic electricity
grid, for the Q-learning battery-manager project.

STATE SPACE (24 states = 4 Time x 3 Battery x 2 Price)
    Time        : Morning, Afternoon, Evening, Night
    Battery     : Empty, Half, Full
    Grid Price  : Low (Rs 2), High (Rs 10)

ACTION SPACE (3 actions)
    Charge      : Battery level +1   (buy electricity -> costs money)
    Discharge   : Battery level -1   (sell electricity -> earns money)
    Idle        : no change, no reward

DYNAMICS
    - Time always advances one slot per step: Morning -> Afternoon ->
      Evening -> Night -> Morning -> ...  A "day" = 4 steps.
    - The price for the *new* time slot is drawn stochastically once the
      clock advances, using the probabilities in PRICE_PROBABILITIES below.
      These encode the scenario's hints ("90% chance of High price in the
      Evening, 90% chance of Low price at Night") plus reasonable
      assumptions for Morning/Afternoon (documented below).
    - Charging an already-Full battery, or discharging an already-Empty
      battery, is an invalid action: it yields a -15 penalty and the
      battery level does NOT change (time still advances as normal).

REWARDS
    Charge    -> -price   (money spent buying electricity)
    Discharge -> +price   (money earned selling electricity)
    Idle      -> 0
    Invalid Charge/Discharge (full/empty battery) -> -15, no state change
"""

import random

# ---------------------------------------------------------------------
# State / action vocabularies
# ---------------------------------------------------------------------
TIMES = ["Morning", "Afternoon", "Evening", "Night"]
BATTERY_LEVELS = ["Empty", "Half", "Full"]
PRICE_LEVELS = ["Low", "High"]
PRICE_VALUES = {"Low": 2, "High": 10}   # Rs per unit, as specified in the brief

ACTIONS = ["Charge", "Discharge", "Idle"]
ACTION_CHARGE, ACTION_DISCHARGE, ACTION_IDLE = 0, 1, 2

INVALID_ACTION_PENALTY = -15

# ---------------------------------------------------------------------
# Stochastic price model, P(price | time of day)
# The brief specifies Evening (90% High) and Night (90% Low) explicitly.
# Morning/Afternoon are reasonable assumptions for a typical demand curve:
# prices are cheaper in the morning as demand ramps up, and roughly even
# through the afternoon.
# ---------------------------------------------------------------------
PRICE_PROBABILITIES = {
    "Morning":   {"Low": 0.6, "High": 0.4},
    "Afternoon": {"Low": 0.5, "High": 0.5},
    "Evening":   {"Low": 0.1, "High": 0.9},
    "Night":     {"Low": 0.9, "High": 0.1},
}


def sample_price(time_name, rng=random):
    """Sample a price name ('Low'/'High') for the given time-of-day name."""
    probs = PRICE_PROBABILITIES[time_name]
    return "Low" if rng.random() < probs["Low"] else "High"


class BatteryEnv:
    """
    A minimal, dependency-free Gym-like environment.

    State is represented as a tuple of indices: (time_idx, battery_idx, price_idx)
        time_idx    in 0..3  -> TIMES[time_idx]
        battery_idx in 0..2  -> BATTERY_LEVELS[battery_idx]
        price_idx   in 0..1  -> PRICE_LEVELS[price_idx]

    This directly matches a 24-cell tabular Q-table of shape (4, 3, 2, 3).
    """

    def __init__(self, seed=None, start_battery_idx=1):
        self.rng = random.Random(seed)
        self.start_battery_idx = start_battery_idx  # default: start Half-charged
        self.time_idx = 0
        self.battery_idx = self.start_battery_idx
        self.price_idx = 0
        self.reset()

    def reset(self):
        """Start a fresh simulation at Morning, with the configured starting
        battery level, and a freshly sampled Morning price."""
        self.time_idx = 0
        self.battery_idx = self.start_battery_idx
        price_name = sample_price(TIMES[self.time_idx], self.rng)
        self.price_idx = PRICE_LEVELS.index(price_name)
        return self.state

    @property
    def state(self):
        return (self.time_idx, self.battery_idx, self.price_idx)

    def step(self, action_idx):
        """
        Apply an action and advance the simulation by one time slot.

        Returns: (next_state, reward, day_finished)
            next_state    : tuple (time_idx, battery_idx, price_idx)
            reward        : float
            day_finished  : True exactly when the clock wraps back to Morning
                             (i.e. a full day of 4 steps has elapsed) -- useful
                             for tracking per-day profit during training.
        """
        current_price = PRICE_VALUES[PRICE_LEVELS[self.price_idx]]
        reward = 0.0

        if action_idx == ACTION_CHARGE:
            if self.battery_idx == BATTERY_LEVELS.index("Full"):
                reward = INVALID_ACTION_PENALTY  # battery unchanged
            else:
                reward = -current_price
                self.battery_idx += 1

        elif action_idx == ACTION_DISCHARGE:
            if self.battery_idx == BATTERY_LEVELS.index("Empty"):
                reward = INVALID_ACTION_PENALTY  # battery unchanged
            else:
                reward = current_price
                self.battery_idx -= 1

        elif action_idx == ACTION_IDLE:
            reward = 0.0

        else:
            raise ValueError(f"Unknown action index: {action_idx}")

        # Advance the clock and draw a new stochastic price for the new slot.
        self.time_idx = (self.time_idx + 1) % len(TIMES)
        new_price_name = sample_price(TIMES[self.time_idx], self.rng)
        self.price_idx = PRICE_LEVELS.index(new_price_name)

        day_finished = (self.time_idx == 0)
        return self.state, reward, day_finished

    # -------------------------------------------------------------
    # Convenience for readable printing
    # -------------------------------------------------------------
    @staticmethod
    def describe_state(state):
        t, b, p = state
        return f"{TIMES[t]:<9} | Battery={BATTERY_LEVELS[b]:<5} | Price={PRICE_LEVELS[p]:<4}"
