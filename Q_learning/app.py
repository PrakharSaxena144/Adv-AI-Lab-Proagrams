"""
Streamlit UI for the Smart-Home Battery Q-Learning project.

Run with:
    streamlit run app.py

Tabs:
    1. Training Convergence -- train preset or custom (alpha, gamma,
       epsilon-decay) configurations and watch the learning curve.
    2. Policy Table          -- the learned optimal action for all 24
       states, plus a value-function heatmap.
    3. 30-Day Test           -- run the greedy (no-exploration) policy
       for N days and see the profit breakdown.
    4. Live Simulation       -- step through the environment one time
       slot at a time, either letting the agent act greedily or
       overriding it manually, and watch the battery / profit evolve.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from environment import BatteryEnv, TIMES, BATTERY_LEVELS, PRICE_LEVELS, PRICE_VALUES, ACTIONS
from q_learning_agent import QLearningAgent
from train import train_agent, test_agent, STEPS_PER_DAY
from plot_training import moving_average

st.set_page_config(page_title="Battery Q-Learning", layout="wide")

PRESET_CONFIGS = [
    {"name": "Fast learner, myopic", "alpha": 0.3, "gamma": 0.70,
     "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_decay": 0.995},
    {"name": "Balanced", "alpha": 0.1, "gamma": 0.90,
     "epsilon_start": 1.0, "epsilon_min": 0.05, "epsilon_decay": 0.999},
    {"name": "Slow learner, farsighted", "alpha": 0.05, "gamma": 0.99,
     "epsilon_start": 1.0, "epsilon_min": 0.01, "epsilon_decay": 0.9995},
]


# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
def init_state():
    defaults = {
        "trained_agents": {},        # name -> QLearningAgent
        "profit_histories": {},      # name -> list[float]
        "active_name": None,
        "sim_env": None,
        "sim_state": None,
        "sim_log": [],
        "sim_total_profit": 0.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


def active_agent():
    if st.session_state.active_name is None:
        return None
    return st.session_state.trained_agents.get(st.session_state.active_name)


# --------------------------------------------------------------------------
# Sidebar: training controls
# --------------------------------------------------------------------------
st.sidebar.title("Train the Agent")

mode = st.sidebar.radio("Training mode", ["Preset comparison (3 configs)", "Custom single config"])

if mode == "Preset comparison (3 configs)":
    n_days_preset = st.sidebar.number_input(
        "Training days per config", min_value=10, max_value=20000, value=5000, step=100
    )
    if st.sidebar.button("Train all 3 presets", use_container_width=True):
        progress_bar = st.sidebar.progress(0.0, text="Starting...")
        for cfg in PRESET_CONFIGS:
            def _cb(day, n, name=cfg["name"]):
                progress_bar.progress(day / n, text=f"Training '{name}': day {day}/{n}")
            agent, history = train_agent(
                alpha=cfg["alpha"], gamma=cfg["gamma"],
                epsilon_start=cfg["epsilon_start"], epsilon_min=cfg["epsilon_min"],
                epsilon_decay=cfg["epsilon_decay"], n_days=int(n_days_preset),
                progress_callback=_cb,
            )
            st.session_state.trained_agents[cfg["name"]] = agent
            st.session_state.profit_histories[cfg["name"]] = history
        progress_bar.empty()
        # Default the active agent to whichever preset converged best.
        best_name = max(
            st.session_state.profit_histories,
            key=lambda n: np.mean(st.session_state.profit_histories[n][-200:])
        )
        st.session_state.active_name = best_name
        st.sidebar.success(f"Done. Best converged preset: '{best_name}'")

else:
    alpha = st.sidebar.slider("Alpha (learning rate)", 0.01, 1.0, 0.10, 0.01)
    gamma = st.sidebar.slider("Gamma (discount factor)", 0.0, 0.999, 0.90, 0.01)
    epsilon_start = st.sidebar.slider("Epsilon start", 0.0, 1.0, 1.0, 0.05)
    epsilon_min = st.sidebar.slider("Epsilon min", 0.0, 0.5, 0.05, 0.01)
    epsilon_decay = st.sidebar.select_slider(
        "Epsilon decay rate (per day)",
        options=[0.990, 0.995, 0.998, 0.999, 0.9995, 0.9998, 0.9999],
        value=0.999,
    )
    n_days_custom = st.sidebar.number_input(
        "Training days", min_value=100, max_value=20000, value=5000, step=100
    )
    custom_name = st.sidebar.text_input("Save this config as", value="Custom")

    if st.sidebar.button("Train custom agent", use_container_width=True):
        progress_bar = st.sidebar.progress(0.0, text="Starting...")

        def _cb(day, n):
            progress_bar.progress(day / n, text=f"Training day {day}/{n}")

        agent, history = train_agent(
            alpha=alpha, gamma=gamma, epsilon_start=epsilon_start,
            epsilon_min=epsilon_min, epsilon_decay=epsilon_decay,
            n_days=int(n_days_custom), progress_callback=_cb,
        )
        progress_bar.empty()
        st.session_state.trained_agents[custom_name] = agent
        st.session_state.profit_histories[custom_name] = history
        st.session_state.active_name = custom_name
        st.sidebar.success(f"Trained and saved as '{custom_name}'")

# Agent selector (once at least one agent exists)
if st.session_state.trained_agents:
    st.sidebar.markdown("---")
    names = list(st.session_state.trained_agents.keys())
    default_idx = names.index(st.session_state.active_name) if st.session_state.active_name in names else 0
    chosen = st.sidebar.selectbox("Active agent (used in tabs below)", names, index=default_idx)
    st.session_state.active_name = chosen


# --------------------------------------------------------------------------
# Main content
# --------------------------------------------------------------------------
st.title("Smart-Home Battery Manager — Tabular Q-Learning")
st.caption(
    "State = (Time, Battery Level, Grid Price) &nbsp;·&nbsp; "
    "Actions = Charge / Discharge / Idle &nbsp;·&nbsp; "
    "Train an agent from the sidebar, then explore its policy, test it, or step through a live simulation."
)

if not st.session_state.trained_agents:
    st.info("No agent trained yet. Use the sidebar to train a preset comparison or a custom config.")
    st.stop()

agent = active_agent()

tab1, tab2, tab3, tab4 = st.tabs(
    ["📈 Training Convergence", "📋 Policy Table", "🧪 30-Day Test", "🎮 Live Simulation"]
)

# --------------------------------------------------------------------------
# TAB 1: Training convergence
# --------------------------------------------------------------------------
with tab1:
    st.subheader("Daily profit during training (100-day moving average)")
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, history in st.session_state.profit_histories.items():
        smoothed = moving_average(history, window=min(100, max(1, len(history) // 5) or 1))
        ax.plot(smoothed, label=name, linewidth=1.6)
    ax.set_xlabel("Training day")
    ax.set_ylabel("Daily profit (Rs)")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    st.markdown("#### Convergence summary")
    rows = []
    for name, history in st.session_state.profit_histories.items():
        tail = history[-200:] if len(history) >= 200 else history
        rows.append({
            "Config": name,
            "Training days": len(history),
            "Avg profit (final 200 days)": round(float(np.mean(tail)), 2),
            "Final epsilon": round(st.session_state.trained_agents[name].epsilon, 4),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# --------------------------------------------------------------------------
# TAB 2: Policy table + value-function heatmap
# --------------------------------------------------------------------------
with tab2:
    st.subheader(f"Learned policy — agent: '{st.session_state.active_name}'")

    df_policy = pd.DataFrame(agent.policy_table())

    def highlight_action(val):
        colors = {"Charge": "background-color:#DDEBF7", "Discharge": "background-color:#FDE9D9",
                  "Idle": "background-color:#EAEAEA"}
        return colors.get(val, "")

    st.dataframe(
        df_policy.style.applymap(highlight_action, subset=["Best Action"]),
        use_container_width=True, hide_index=True,
    )

    st.markdown("#### Value function heatmap — V(s) = max over actions of Q(s, a)")
    st.caption("Rows = Time of day, Columns = Battery level. Each cell is annotated with the best action.")

    n_t, n_b = len(TIMES), len(BATTERY_LEVELS)
    fig2, axes = plt.subplots(1, len(PRICE_LEVELS), figsize=(11, 4.5))
    if len(PRICE_LEVELS) == 1:
        axes = [axes]
    for p_idx, price_name in enumerate(PRICE_LEVELS):
        value_grid = np.max(agent.Q[:, :, p_idx, :], axis=-1)  # shape (time, battery)
        best_action_grid = np.argmax(agent.Q[:, :, p_idx, :], axis=-1)
        ax = axes[p_idx]
        im = ax.imshow(value_grid, cmap="Greens", aspect="auto")
        ax.set_title(f"Price = {price_name} (Rs {PRICE_VALUES[price_name]})")
        ax.set_xticks(range(n_b))
        ax.set_xticklabels(BATTERY_LEVELS)
        ax.set_yticks(range(n_t))
        ax.set_yticklabels(TIMES)
        for t in range(n_t):
            for b in range(n_b):
                ax.text(b, t, f"{ACTIONS[best_action_grid[t, b]]}\n{value_grid[t, b]:.1f}",
                        ha="center", va="center", fontsize=8)
        fig2.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig2.tight_layout()
    st.pyplot(fig2)

# --------------------------------------------------------------------------
# TAB 3: 30-day (or custom) test run, no exploration
# --------------------------------------------------------------------------
with tab3:
    st.subheader(f"Greedy test run — agent: '{st.session_state.active_name}'")
    test_days = st.slider("Number of test days", min_value=5, max_value=90, value=30, step=5)
    test_seed = st.number_input("Test environment seed", value=123, step=1)

    if st.button("Run test", key="run_test_btn"):
        total_profit, daily_profits = test_agent(agent, n_days=test_days, seed=int(test_seed))
        st.session_state["last_test_result"] = (total_profit, daily_profits, test_days)

    if "last_test_result" in st.session_state:
        total_profit, daily_profits, ran_days = st.session_state["last_test_result"]
        c1, c2 = st.columns(2)
        c1.metric(f"Total profit ({ran_days} days)", f"Rs {total_profit:.2f}")
        c2.metric("Average profit / day", f"Rs {total_profit / ran_days:.2f}")

        fig3, ax3 = plt.subplots(figsize=(10, 4))
        colors = ["#2E7D32" if p >= 0 else "#C62828" for p in daily_profits]
        ax3.bar(range(1, ran_days + 1), daily_profits, color=colors)
        ax3.axhline(0, color="black", linewidth=0.8)
        ax3.set_xlabel("Test day")
        ax3.set_ylabel("Profit (Rs)")
        ax3.set_title("Daily profit during greedy test run (epsilon = 0)")
        st.pyplot(fig3)

        with st.expander("Day-by-day breakdown"):
            st.dataframe(
                pd.DataFrame({"Day": range(1, ran_days + 1), "Profit (Rs)": daily_profits}),
                use_container_width=True, hide_index=True,
            )
    else:
        st.info("Click 'Run test' to evaluate the active agent's greedy policy.")

# --------------------------------------------------------------------------
# TAB 4: Live, step-by-step simulation
# --------------------------------------------------------------------------
with tab4:
    st.subheader(f"Live simulation — agent: '{st.session_state.active_name}'")

    control_col, view_col = st.columns([1, 2])

    with control_col:
        if st.button("Reset simulation", use_container_width=True):
            st.session_state.sim_env = BatteryEnv(seed=None, start_battery_idx=1)
            st.session_state.sim_state = st.session_state.sim_env.reset()
            st.session_state.sim_log = []
            st.session_state.sim_total_profit = 0.0

        if st.session_state.sim_env is None:
            st.session_state.sim_env = BatteryEnv(seed=None, start_battery_idx=1)
            st.session_state.sim_state = st.session_state.sim_env.reset()

        action_choice = st.radio(
            "Action source for the next step",
            ["Agent decides (greedy)", "Charge", "Discharge", "Idle"],
        )

        def take_step(n_steps=1):
            env = st.session_state.sim_env
            for _ in range(n_steps):
                state = st.session_state.sim_state
                if action_choice == "Agent decides (greedy)":
                    action_idx = agent.choose_action(state, greedy=True)
                else:
                    action_idx = ACTIONS.index(action_choice)
                next_state, reward, day_finished = env.step(action_idx)
                st.session_state.sim_log.append({
                    "Time": TIMES[state[0]], "Battery": BATTERY_LEVELS[state[1]],
                    "Price": PRICE_LEVELS[state[2]], "Action": ACTIONS[action_idx],
                    "Reward (Rs)": reward,
                })
                st.session_state.sim_total_profit += reward
                st.session_state.sim_state = next_state

        b1, b2, b3 = st.columns(3)
        if b1.button("Step (1 slot)", use_container_width=True):
            take_step(1)
        if b2.button("Run 1 day", use_container_width=True):
            take_step(STEPS_PER_DAY)
        if b3.button("Run 5 days", use_container_width=True):
            take_step(STEPS_PER_DAY * 5)

        st.metric("Cumulative profit", f"Rs {st.session_state.sim_total_profit:.2f}")

    with view_col:
        t_idx, b_idx, p_idx = st.session_state.sim_state
        st.markdown(f"**Current time:** {TIMES[t_idx]}  &nbsp;|&nbsp; "
                    f"**Grid price:** {PRICE_LEVELS[p_idx]} (Rs {PRICE_VALUES[PRICE_LEVELS[p_idx]]})")
        st.markdown(f"**Battery level:** {BATTERY_LEVELS[b_idx]}")
        st.progress(b_idx / (len(BATTERY_LEVELS) - 1))

        if st.session_state.sim_log:
            st.markdown("#### Recent steps (most recent first)")
            log_df = pd.DataFrame(st.session_state.sim_log)
            st.dataframe(log_df.iloc[::-1], use_container_width=True, hide_index=True, height=250)

            cumulative = np.cumsum([r["Reward (Rs)"] for r in st.session_state.sim_log])
            fig4, ax4 = plt.subplots(figsize=(8, 3.2))
            ax4.plot(range(1, len(cumulative) + 1), cumulative, marker="o", markersize=3, color="#1565C0")
            ax4.axhline(0, color="black", linewidth=0.8)
            ax4.set_xlabel("Step")
            ax4.set_ylabel("Cumulative profit (Rs)")
            ax4.grid(alpha=0.3)
            st.pyplot(fig4)
        else:
            st.info("No steps taken yet. Use the controls on the left to step through the simulation.")
