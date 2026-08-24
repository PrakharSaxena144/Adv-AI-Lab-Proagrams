"""
train.py
--------
Trains the tabular Q-learning battery-manager agent for 5,000 simulated
days, compares several (alpha, gamma, epsilon-decay) hyperparameter
settings, prints the final learned policy for all 24 states, and reports
total profit from a 30-day greedy (no-exploration) test run.

Run with:
    python train.py
"""

import numpy as np

from environment import BatteryEnv, ACTIONS
from q_learning_agent import QLearningAgent

N_TRAIN_DAYS = 5000
N_TEST_DAYS = 30
STEPS_PER_DAY = 4  # Morning, Afternoon, Evening, Night


# ---------------------------------------------------------------------
def train_agent(alpha, gamma, epsilon_start, epsilon_min, epsilon_decay,
                 n_days=N_TRAIN_DAYS, seed=42, progress_callback=None):
    """
    Train one agent for n_days simulated days (each day = 4 time steps).
    Returns (trained_agent, daily_profit_history).

    progress_callback, if given, is called as progress_callback(day, n_days)
    after every completed training day -- purely for UI progress bars, and
    has no effect on the training itself.
    """
    env = BatteryEnv(seed=seed)
    agent = QLearningAgent(alpha=alpha, gamma=gamma,
                            epsilon_start=epsilon_start, epsilon_min=epsilon_min,
                            epsilon_decay=epsilon_decay, seed=seed)

    state = env.reset()
    daily_profit_history = []
    running_day_profit = 0.0

    for day in range(n_days):
        for _ in range(STEPS_PER_DAY):
            action = agent.choose_action(state, greedy=False)
            next_state, reward, day_finished = env.step(action)
            agent.update(state, action, reward, next_state)
            running_day_profit += reward
            state = next_state

        # One simulated day has elapsed -> decay epsilon, log profit.
        daily_profit_history.append(running_day_profit)
        running_day_profit = 0.0
        agent.decay_epsilon()

        if progress_callback is not None:
            progress_callback(day + 1, n_days)

    return agent, daily_profit_history


# ---------------------------------------------------------------------
def test_agent(agent, n_days=N_TEST_DAYS, seed=123):
    """
    Run the agent for n_days with NO exploration (pure greedy policy),
    starting from a fresh environment. Returns total profit and a
    day-by-day breakdown.
    """
    env = BatteryEnv(seed=seed)
    state = env.reset()

    total_profit = 0.0
    daily_profits = []

    for day in range(n_days):
        day_profit = 0.0
        for _ in range(STEPS_PER_DAY):
            action = agent.choose_action(state, greedy=True)  # epsilon = 0
            next_state, reward, day_finished = env.step(action)
            day_profit += reward
            state = next_state
        daily_profits.append(day_profit)
        total_profit += day_profit

    return total_profit, daily_profits


# ---------------------------------------------------------------------
def print_policy_table(agent):
    rows = agent.policy_table()
    header = f"{'Time':<10}{'Battery':<9}{'Price':<7}{'Best Action':<12}{'Q(Charge)':>11}{'Q(Discharge)':>14}{'Q(Idle)':>10}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['Time']:<10}{row['Battery']:<9}{row['Price']:<7}{row['Best Action']:<12}"
              f"{row['Q(Charge)']:>11}{row['Q(Discharge)']:>14}{row['Q(Idle)']:>10}")


def summarize_convergence(daily_profit_history, last_n=200):
    """Average daily profit over the last `last_n` training days, as a
    rough indicator of how well the policy converged."""
    tail = daily_profit_history[-last_n:]
    return float(np.mean(tail))


# ---------------------------------------------------------------------
def main():
    # ------------------------------------------------------------------
    # Try a few different hyperparameter configurations, as requested:
    # different alpha (learning rate), gamma (discount), and epsilon-decay
    # strategies. We compare their training convergence, then take the
    # best-performing configuration forward for the final policy + test.
    # ------------------------------------------------------------------
    configs = [
        {"name": "Fast learner, myopic",     "alpha": 0.3, "gamma": 0.70, "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_decay": 0.995},
        {"name": "Balanced",                 "alpha": 0.1, "gamma": 0.90, "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_decay": 0.999},
        {"name": "Slow learner, farsighted",  "alpha": 0.05, "gamma": 0.99, "epsilon_start": 1.0, "epsilon_min": 0.01, "epsilon_decay": 0.9995},
    ]

    print("=" * 80)
    print(f"TRAINING {len(configs)} HYPERPARAMETER CONFIGURATIONS FOR {N_TRAIN_DAYS} DAYS EACH")
    print("=" * 80)

    results = []
    for cfg in configs:
        agent, profit_history = train_agent(
            alpha=cfg["alpha"], gamma=cfg["gamma"],
            epsilon_start=cfg["epsilon_start"], epsilon_min=cfg["epsilon_min"],
            epsilon_decay=cfg["epsilon_decay"], n_days=N_TRAIN_DAYS,
        )
        avg_last_200 = summarize_convergence(profit_history, last_n=200)
        results.append({
            "config": cfg, "agent": agent,
            "profit_history": profit_history, "avg_last_200_days": avg_last_200,
        })
        print(f"\n[{cfg['name']}]  alpha={cfg['alpha']}, gamma={cfg['gamma']}, "
              f"epsilon_decay={cfg['epsilon_decay']}, epsilon_min={cfg['epsilon_min']}")
        print(f"  Avg daily profit over final 200 training days: Rs {avg_last_200:.2f}")
        print(f"  Final epsilon after training: {agent.epsilon:.4f}")

    # Pick the best-converged configuration (highest average profit in the
    # last 200 training days, once exploration has mostly died down).
    best = max(results, key=lambda r: r["avg_last_200_days"])
    print("\n" + "=" * 80)
    print(f"BEST CONFIGURATION: '{best['config']['name']}' "
          f"(avg daily profit over final 200 days = Rs {best['avg_last_200_days']:.2f})")
    print("=" * 80)

    best_agent = best["agent"]

    # ------------------------------------------------------------------
    # Final learned (optimal) policy, printed for all 24 states
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("FINAL OPTIMAL POLICY (all 24 states)")
    print("=" * 80)
    print_policy_table(best_agent)

    # ------------------------------------------------------------------
    # 30-day test run with NO exploration (pure exploitation)
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"{N_TEST_DAYS}-DAY TEST RUN (greedy policy, epsilon = 0, no exploration)")
    print("=" * 80)
    total_profit, daily_profits = test_agent(best_agent, n_days=N_TEST_DAYS)

    for day_idx, profit in enumerate(daily_profits, start=1):
        print(f"  Day {day_idx:>2}: Rs {profit:>7.2f}")

    print("-" * 40)
    print(f"TOTAL PROFIT over {N_TEST_DAYS} test days: Rs {total_profit:.2f}")
    print(f"AVERAGE PROFIT per test day:              Rs {total_profit / N_TEST_DAYS:.2f}")

    return results, best_agent, total_profit


if __name__ == "__main__":
    main()
