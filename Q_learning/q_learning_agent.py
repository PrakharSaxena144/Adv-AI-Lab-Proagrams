"""
q_learning_agent.py
--------------------
A tabular Q-learning agent for the battery-manager problem.

The Q-table is a plain 4-dimensional numpy array of shape
(4 times, 3 battery levels, 2 price levels, 3 actions) = 72 entries,
which is the direct tabular representation of the 24-state x 3-action
problem described in the brief.

Update rule (standard Q-learning / off-policy TD control):

    Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') - Q(s, a) ]

    alpha (learning rate)   -> how much new information overrides old estimates
    gamma (discount factor) -> how much future reward matters vs immediate reward
    epsilon (exploration)   -> probability of taking a random action instead
                                of the current best-known action; decayed over
                                training so the agent explores early and
                                exploits late.
"""

import numpy as np

from environment import TIMES, BATTERY_LEVELS, PRICE_LEVELS, ACTIONS


class QLearningAgent:
    def __init__(self, alpha=0.1, gamma=0.9,
                 epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.999,
                 seed=None):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.n_times = len(TIMES)
        self.n_battery = len(BATTERY_LEVELS)
        self.n_price = len(PRICE_LEVELS)
        self.n_actions = len(ACTIONS)

        # Q[time_idx, battery_idx, price_idx, action_idx]
        self.Q = np.zeros((self.n_times, self.n_battery, self.n_price, self.n_actions))

        self.rng = np.random.default_rng(seed)

    # -------------------------------------------------------------
    def choose_action(self, state, greedy=False):
        """
        Epsilon-greedy action selection.
        greedy=True forces pure exploitation (used for testing/deployment,
        i.e. epsilon effectively = 0).
        """
        if (not greedy) and (self.rng.random() < self.epsilon):
            return int(self.rng.integers(0, self.n_actions))
        q_values = self.Q[state]
        # Break ties randomly instead of always picking the first max index,
        # so the agent doesn't develop an arbitrary bias among equally-good actions.
        best = np.flatnonzero(q_values == q_values.max())
        return int(self.rng.choice(best))

    # -------------------------------------------------------------
    def update(self, state, action, reward, next_state):
        """One step of the Q-learning (Bellman) update."""
        best_next_q = np.max(self.Q[next_state])
        td_target = reward + self.gamma * best_next_q
        td_error = td_target - self.Q[state][action]
        self.Q[state][action] += self.alpha * td_error

    # -------------------------------------------------------------
    def decay_epsilon(self):
        """Multiplicative (exponential) epsilon decay, called once per
        completed day/episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # -------------------------------------------------------------
    def policy_table(self):
        """
        Returns the greedy (learned) policy for every one of the 24 states
        as a list of dicts -- convenient for pretty-printing or exporting.
        """
        rows = []
        for t in range(self.n_times):
            for b in range(self.n_battery):
                for p in range(self.n_price):
                    q_values = self.Q[t, b, p]
                    best_action_idx = int(np.argmax(q_values))
                    rows.append({
                        "Time": TIMES[t],
                        "Battery": BATTERY_LEVELS[b],
                        "Price": PRICE_LEVELS[p],
                        "Best Action": ACTIONS[best_action_idx],
                        "Q(Charge)": round(float(q_values[0]), 3),
                        "Q(Discharge)": round(float(q_values[1]), 3),
                        "Q(Idle)": round(float(q_values[2]), 3),
                    })
        return rows
