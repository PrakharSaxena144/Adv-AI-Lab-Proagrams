"""
plot_training.py
-----------------
Trains the three hyperparameter configurations from train.py and plots
their daily-profit learning curves (moving-average smoothed) on one chart,
so you can visually compare convergence speed and final performance.

Run with:
    python plot_training.py
Produces: training_convergence.png
"""

import numpy as np
import matplotlib.pyplot as plt

from train import train_agent, N_TRAIN_DAYS


def moving_average(x, window=100):
    x = np.array(x, dtype=float)
    if len(x) < window:
        return x
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


def main():
    configs = [
        {"name": "Fast learner, myopic (alpha=0.3, gamma=0.70)", "alpha": 0.3, "gamma": 0.70,
         "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_decay": 0.995},
        {"name": "Balanced (alpha=0.1, gamma=0.90)", "alpha": 0.1, "gamma": 0.90,
         "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_decay": 0.999},
        {"name": "Slow learner, farsighted (alpha=0.05, gamma=0.99)", "alpha": 0.05, "gamma": 0.99,
         "epsilon_start": 1.0, "epsilon_min": 0.01, "epsilon_decay": 0.9995},
    ]

    plt.figure(figsize=(11, 6))
    for cfg in configs:
        _, profit_history = train_agent(
            alpha=cfg["alpha"], gamma=cfg["gamma"],
            epsilon_start=cfg["epsilon_start"], epsilon_min=cfg["epsilon_min"],
            epsilon_decay=cfg["epsilon_decay"], n_days=N_TRAIN_DAYS,
        )
        smoothed = moving_average(profit_history, window=100)
        plt.plot(smoothed, label=cfg["name"], linewidth=1.6)

    plt.xlabel("Training day")
    plt.ylabel("Daily profit (Rs), 100-day moving average")
    plt.title(f"Q-Learning Convergence over {N_TRAIN_DAYS} Training Days")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("training_convergence.png", dpi=150)
    print("Saved plot to training_convergence.png")


if __name__ == "__main__":
    main()
