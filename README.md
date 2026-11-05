# AJSR-Manuscript-Python
The code used for my research is in this repository 
[Mason_Final_Cachexia_Model.py](https://github.com/user-attachments/files/34400359/Mason_Final_Cachexia_Model.py)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# FINAL CANCER CACHEXIA MODEL
# ============================================================

# -----------------------------
# BASE MODEL PARAMETERS
# -----------------------------
M0 = 100.0
Mref = 100.0

S_base = 1.05
B_base = 1.00

kappa_S = 0.005
kappa_B = 0.004

alpha = 0.60       # exercise effect
beta = 0.40        # protein effect
gamma = 0.60       # inflammation -> breakdown
resistance = 1.20  # anabolic resistance

weeks = 24
N = 400

# Biological variability
cv_intervention = 0.20
cv_inflammation = 0.10
cv_baseline = 0.03

# Reproducibility
MAIN_SEED = 2026
EARLY_CALIBRATION_SEED = 111
LATE_CALIBRATION_SEED = 222

# Published calibration targets
# Four simulated weeks are treated as approximately one month.
TARGET_EARLY = -0.29
TARGET_LATE = -3.70


# ============================================================
# INFLAMMATION PROFILES
# ============================================================

def constant_inflammation(value):
    return np.full(weeks, value, dtype=float)


def progressive_inflammation(scale):
    """
    Exploratory advanced-state profile.
    Base profile:
      weeks 1-8   = 0.9
      weeks 9-16  = 1.4
      weeks 17-24 = 1.9
    """
    I = np.zeros(weeks)
    I[0:8] = 0.9 * scale
    I[8:16] = 1.4 * scale
    I[16:24] = 1.9 * scale
    return I


# ============================================================
# SIMULATED COHORT
# ============================================================

def generate_cohort(seed):
    """
    Generates biological-response multipliers once for each
    simulated individual. These values remain fixed over time.
    """
    rng = np.random.default_rng(seed)

    a_scales = []
    b_scales = []
    g_scales = []
    s_scales = []
    bb_scales = []

    for _ in range(N):
        a_scales.append(rng.lognormal(mean=0.0, sigma=cv_intervention))
        b_scales.append(rng.lognormal(mean=0.0, sigma=cv_intervention))
        g_scales.append(rng.lognormal(mean=0.0, sigma=cv_inflammation))
        s_scales.append(rng.lognormal(mean=0.0, sigma=cv_baseline))
        bb_scales.append(rng.lognormal(mean=0.0, sigma=cv_baseline))

    return {
        "alpha_scale": np.array(a_scales),
        "beta_scale": np.array(b_scales),
        "gamma_scale": np.array(g_scales),
        "S_scale": np.array(s_scales),
        "B_scale": np.array(bb_scales),
    }


# ============================================================
# ONE-WEEK MODEL STEP
# ============================================================

def step_one_week(
    M,
    I,
    E,
    P,
    cohort,
    alpha_value=alpha,
    beta_value=beta,
    resistance_value=resistance,
):
    resistance_factor = 1.0 + resistance_value * I

    synthesis = (
        (S_base * cohort["S_scale"])
        * (1.0 - kappa_S * (M / Mref))
        + (
            (alpha_value * cohort["alpha_scale"]) * E
            + (beta_value * cohort["beta_scale"]) * P
        )
        / resistance_factor
    )

    breakdown = (
        (
            B_base * cohort["B_scale"]
            + gamma * cohort["gamma_scale"] * I
        )
        * (1.0 + kappa_B * (M / Mref))
    )

    return np.maximum(0.0, M + synthesis - breakdown)


# ============================================================
# FULL 24-WEEK SIMULATION
# ============================================================

def simulate(
    E_profile,
    P_profile,
    I_profile,
    cohort,
    alpha_value=alpha,
    beta_value=beta,
    resistance_value=resistance,
):
    trajectories = np.zeros((N, weeks + 1))
    trajectories[:, 0] = M0

    for t in range(weeks):
        trajectories[:, t + 1] = step_one_week(
            trajectories[:, t],
            I_profile[t],
            E_profile[t],
            P_profile[t],
            cohort,
            alpha_value=alpha_value,
            beta_value=beta_value,
            resistance_value=resistance_value,
        )

    return trajectories


# ============================================================
# SUMMARY FUNCTIONS
# ============================================================

def summarize(trajs):
    end = trajs[:, -1]
    pct_change = (end - trajs[:, 0]) / trajs[:, 0] * 100.0

    return {
        "week24_mean": np.mean(end),
        "week24_p10": np.percentile(end, 10),
        "week24_p90": np.percentile(end, 90),
        "pct_change": np.mean(pct_change),
    }


def four_week_change(trajs):
    return np.mean(
        (trajs[:, 4] - trajs[:, 0])
        / trajs[:, 0]
        * 100.0
    )


# ============================================================
# BASIC INTERVENTION PROFILES
# ============================================================

E_none = np.zeros(weeks)
E_all = np.ones(weeks)

P_normal = np.ones(weeks)
P_high = np.full(weeks, 2.0)


def eight_week_intervention(start):
    E = np.zeros(weeks)
    P = np.ones(weeks)

    E[start:start + 8] = 1.0
    P[start:start + 8] = 2.0

    return E, P


# ============================================================
# 1. CALIBRATION
# ============================================================

early_calibration_cohort = generate_cohort(EARLY_CALIBRATION_SEED)
late_calibration_cohort = generate_cohort(LATE_CALIBRATION_SEED)

# Earlier-state calibration
best_early = None

for I_value in np.linspace(0.0, 2.5, 101):
    I_profile = constant_inflammation(I_value)

    traj = simulate(
        E_none,
        P_normal,
        I_profile,
        early_calibration_cohort,
    )

    model_change = four_week_change(traj)
    error = abs(model_change - TARGET_EARLY)

    if best_early is None or error < best_early["error"]:
        best_early = {
            "inflammation": I_value,
            "model_change": model_change,
            "error": error,
        }

# Advanced-state calibration
best_late = None

for scale in np.linspace(0.2, 3.0, 141):
    I_profile = progressive_inflammation(scale)

    traj = simulate(
        E_none,
        P_normal,
        I_profile,
        late_calibration_cohort,
    )

    model_change = four_week_change(traj)
    error = abs(model_change - TARGET_LATE)

    if best_late is None or error < best_late["error"]:
        best_late = {
            "scale": scale,
            "model_change": model_change,
            "error": error,
        }

print("\n======================================")
print("CALIBRATION RESULTS")
print("======================================")
print(best_early)
print(best_late)

calibration_table = pd.DataFrame([
    {
        "State": "Earlier",
        "Target_4week_pct": TARGET_EARLY,
        "Model_4week_pct": best_early["model_change"],
        "Absolute_error": best_early["error"],
    },
    {
        "State": "Advanced",
        "Target_4week_pct": TARGET_LATE,
        "Model_4week_pct": best_late["model_change"],
        "Absolute_error": best_late["error"],
    },
])

print("\n", calibration_table)
calibration_table.to_csv("calibration_results.csv", index=False)

# ============================================================
# FINAL INFLAMMATION PROFILES
# ============================================================

I_early = constant_inflammation(best_early["inflammation"])
I_late = progressive_inflammation(best_late["scale"])
I_late_constant = constant_inflammation(I_late[0])

# ============================================================
# 2. MAIN SHARED COHORT
# ============================================================

main_cohort = generate_cohort(MAIN_SEED)

# ============================================================
# 3. FIXED INTERVENTION STRATEGIES
# ============================================================

fixed_conditions = {
    "Baseline": (E_none, P_normal),
    "Protein": (E_none, P_high),
    "Exercise": (E_all, P_normal),
    "Protein + Exercise": (E_all, P_high),
}

fixed_rows = []
fixed_trajectories = {
    "Earlier": {},
    "Advanced": {},
}

for state, I_profile in [
    ("Earlier", I_early),
    ("Advanced", I_late),
]:
    for strategy, (E, P) in fixed_conditions.items():
        traj = simulate(E, P, I_profile, main_cohort)
        fixed_trajectories[state][strategy] = traj
        stats = summarize(traj)

        fixed_rows.append({
            "State": state,
            "Strategy": strategy,
            **stats,
        })

fixed_table = pd.DataFrame(fixed_rows)

print("\n======================================")
print("FIXED STRATEGY RESULTS")
print("======================================")
print(fixed_table.round(3).to_string(index=False))

fixed_table.to_csv("fixed_strategy_results.csv", index=False)

# ============================================================
# 4. EQUAL-DURATION TIMING EXPERIMENT
# ============================================================

def run_timing_experiment(I_profile):
    baseline = simulate(
        E_none,
        P_normal,
        I_profile,
        main_cohort,
    )

    baseline_mean = np.mean(baseline[:, -1])
    output = []

    for start, label in [
        (0, "Weeks 1-8"),
        (8, "Weeks 9-16"),
        (16, "Weeks 17-24"),
    ]:
        E, P = eight_week_intervention(start)

        traj = simulate(
            E,
            P,
            I_profile,
            main_cohort,
        )

        final_mean = np.mean(traj[:, -1])

        output.append({
            "Window": label,
            "Final_muscle": final_mean,
            "Benefit_vs_no_intervention": final_mean - baseline_mean,
        })

    return baseline_mean, output


progressive_baseline, progressive_timing = run_timing_experiment(I_late)
constant_baseline, constant_timing = run_timing_experiment(I_late_constant)

timing_rows = []

for x in progressive_timing:
    timing_rows.append({
        "Inflammation": "Progressive",
        **x,
    })

for x in constant_timing:
    timing_rows.append({
        "Inflammation": "Constant at 1.8",
        **x,
    })

timing_table = pd.DataFrame(timing_rows)

print("\n======================================")
print("EQUAL-DURATION TIMING RESULTS")
print("======================================")
print(timing_table.round(4).to_string(index=False))

print("\nProgressive baseline:", progressive_baseline)
print("Constant-inflammation baseline:", constant_baseline)

timing_table.to_csv("timing_results.csv", index=False)

# ============================================================
# 5. ±25% SENSITIVITY ANALYSIS
# ============================================================

sensitivity_cases = [
    ("Exercise -25%", alpha * 0.75, beta, resistance),
    ("Exercise +25%", alpha * 1.25, beta, resistance),
    ("Protein -25%", alpha, beta * 0.75, resistance),
    ("Protein +25%", alpha, beta * 1.25, resistance),
    ("Anabolic resistance -25%", alpha, beta, resistance * 0.75),
    ("Anabolic resistance +25%", alpha, beta, resistance * 1.25),
]

sensitivity_rows = []

for label, alpha_test, beta_test, resistance_test in sensitivity_cases:
    baseline = simulate(
        E_none,
        P_normal,
        I_late,
        main_cohort,
        alpha_value=alpha_test,
        beta_value=beta_test,
        resistance_value=resistance_test,
    )

    baseline_end = np.mean(baseline[:, -1])

    combined = simulate(
        E_all,
        P_high,
        I_late,
        main_cohort,
        alpha_value=alpha_test,
        beta_value=beta_test,
        resistance_value=resistance_test,
    )

    combined_end = np.mean(combined[:, -1])

    timing_benefits = []

    for start in [0, 8, 16]:
        E, P = eight_week_intervention(start)

        traj = simulate(
            E,
            P,
            I_late,
            main_cohort,
            alpha_value=alpha_test,
            beta_value=beta_test,
            resistance_value=resistance_test,
        )

        timing_benefits.append(
            np.mean(traj[:, -1]) - baseline_end
        )

    sensitivity_rows.append({
        "Parameter_change": label,
        "Advanced_combined_week24": combined_end,
        "Weeks_1_8_benefit": timing_benefits[0],
        "Weeks_9_16_benefit": timing_benefits[1],
        "Weeks_17_24_benefit": timing_benefits[2],
    })

sensitivity_table = pd.DataFrame(sensitivity_rows)

print("\n======================================")
print("SENSITIVITY ANALYSIS")
print("======================================")
print(sensitivity_table.round(4).to_string(index=False))

sensitivity_table.to_csv("sensitivity_results.csv", index=False)

# ============================================================
# 6. ADAPTIVE POLICY
# ============================================================

ACTIONS = {
    "None": (0.0, 1.0),
    "Exercise": (1.0, 1.0),
    "Protein": (0.0, 2.0),
    "Both": (1.0, 2.0),
}


def evaluate_action(
    current_M,
    current_week,
    E,
    P,
    I_profile,
    cohort,
    horizon=4,
):
    projected_M = current_M.copy()
    starting_M = current_M.copy()

    remaining = min(horizon, weeks - current_week)

    for h in range(remaining):
        I = I_profile[current_week + h]

        projected_M = step_one_week(
            projected_M,
            I,
            E,
            P,
            cohort,
        )

    pct_change = (
        (projected_M - starting_M)
        / starting_M
        * 100.0
    )

    expected_M = np.mean(projected_M)
    risk = np.mean(pct_change <= -2.0)

    return expected_M, risk


def run_adaptive_policy(
    I_profile,
    cohort,
    risk_threshold=0.10,
    horizon=4,
):
    trajectories = np.zeros((N, weeks + 1))
    trajectories[:, 0] = M0

    decision_rows = []

    for t in range(weeks):
        results = {}

        for name, (E, P) in ACTIONS.items():
            expected_M, risk = evaluate_action(
                trajectories[:, t],
                t,
                E,
                P,
                I_profile,
                cohort,
                horizon=horizon,
            )

            results[name] = {
                "expected_M": expected_M,
                "risk": risk,
            }

        feasible = [
            name
            for name in ACTIONS
            if results[name]["risk"] <= risk_threshold
        ]

        if feasible:
            chosen = max(
                feasible,
                key=lambda name: results[name]["expected_M"],
            )
        else:
            minimum_risk = min(
                results[name]["risk"]
                for name in ACTIONS
            )

            tied = [
                name
                for name in ACTIONS
                if np.isclose(results[name]["risk"], minimum_risk)
            ]

            chosen = max(
                tied,
                key=lambda name: results[name]["expected_M"],
            )

        E_chosen, P_chosen = ACTIONS[chosen]

        trajectories[:, t + 1] = step_one_week(
            trajectories[:, t],
            I_profile[t],
            E_chosen,
            P_chosen,
            cohort,
        )

        row = {
            "Week": t + 1,
            "Chosen_action": chosen,
        }

        for name in ACTIONS:
            row[f"{name}_risk"] = results[name]["risk"]
            row[f"{name}_expected_M"] = results[name]["expected_M"]

        decision_rows.append(row)

    return trajectories, pd.DataFrame(decision_rows)


adaptive_traj, adaptive_table = run_adaptive_policy(
    I_late,
    main_cohort,
)

adaptive_stats = summarize(adaptive_traj)

print("\n======================================")
print("ADAPTIVE POLICY")
print("======================================")
print(adaptive_table[["Week", "Chosen_action"]].to_string(index=False))
print("\nAdaptive week-24 mean:", adaptive_stats["week24_mean"])

adaptive_table.to_csv("adaptive_policy_results.csv", index=False)

# ============================================================
# 7. FIGURES
# ============================================================

def mean_and_band(traj):
    return (
        np.mean(traj, axis=0),
        np.percentile(traj, 10, axis=0),
        np.percentile(traj, 90, axis=0),
    )


x = np.arange(weeks + 1)

# Figure 2: Earlier vs Advanced baseline
plt.figure(figsize=(8, 5))

for label, traj in [
    ("Earlier state", fixed_trajectories["Earlier"]["Baseline"]),
    ("Advanced state", fixed_trajectories["Advanced"]["Baseline"]),
]:
    mean, p10, p90 = mean_and_band(traj)
    plt.plot(x, mean, label=label)
    plt.fill_between(x, p10, p90, alpha=0.15)

plt.xlabel("Week")
plt.ylabel("Muscle mass (arbitrary units)")
plt.title("Baseline Muscle-Loss Trajectories")
plt.legend()
plt.tight_layout()
plt.savefig("figure2_baseline_trajectories.png", dpi=300)
plt.close()

# Figure 3: Fixed strategies
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, state in zip(axes, ["Earlier", "Advanced"]):
    for strategy in fixed_conditions:
        traj = fixed_trajectories[state][strategy]
        mean, p10, p90 = mean_and_band(traj)
        ax.plot(x, mean, label=strategy)
        ax.fill_between(x, p10, p90, alpha=0.10)

    ax.set_title(state)
    ax.set_xlabel("Week")

axes[0].set_ylabel("Muscle mass (arbitrary units)")
axes[1].legend()
plt.tight_layout()
plt.savefig("figure3_fixed_strategies.png", dpi=300)
plt.close()

# Figure 4: Equal-duration timing control
windows = ["Weeks 1-8", "Weeks 9-16", "Weeks 17-24"]

progressive_values = [
    row["Benefit_vs_no_intervention"]
    for row in progressive_timing
]

constant_values = [
    row["Benefit_vs_no_intervention"]
    for row in constant_timing
]

index = np.arange(len(windows))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(
    index - width / 2,
    progressive_values,
    width,
    label="Progressive inflammation",
)
plt.bar(
    index + width / 2,
    constant_values,
    width,
    label="Constant inflammation",
)
plt.xticks(index, windows)
plt.ylabel("Additional week-24 muscle mass vs no intervention")
plt.title("Equal-Duration Intervention Timing")
plt.legend()
plt.tight_layout()
plt.savefig("figure4_timing_control.png", dpi=300)
plt.close()

# Figure 5: Adaptive policy
advanced_baseline = fixed_trajectories["Advanced"]["Baseline"]
advanced_both = fixed_trajectories["Advanced"]["Protein + Exercise"]

plt.figure(figsize=(8, 5))

for label, traj in [
    ("No intervention", advanced_baseline),
    ("Continuous protein + exercise", advanced_both),
    ("Adaptive policy", adaptive_traj),
]:
    mean, _, _ = mean_and_band(traj)
    plt.plot(x, mean, label=label)

plt.xlabel("Week")
plt.ylabel("Muscle mass (arbitrary units)")
plt.title("Adaptive Policy During Advanced Disease")
plt.legend()
plt.tight_layout()
plt.savefig("figure5_adaptive_policy.png", dpi=300)
plt.close()

# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print("\n======================================")
print("FINAL VALUES FOR MANUSCRIPT")
print("======================================")

print("\nEarly calibration:")
print(f"I = {best_early['inflammation']:.2f}")
print(f"4-week change = {best_early['model_change']:.3f}%")

print("\nAdvanced calibration:")
print(f"Scale = {best_late['scale']:.2f}")
print(f"4-week change = {best_late['model_change']:.3f}%")

print("\nTiming benefits - progressive:")
for row in progressive_timing:
    print(row["Window"], f"{row['Benefit_vs_no_intervention']:.3f}")

print("\nTiming benefits - constant:")
for row in constant_timing:
    print(row["Window"], f"{row['Benefit_vs_no_intervention']:.3f}")

print("\nSensitivity ranges:")

print(
    "Advanced combined week-24:",
    sensitivity_table["Advanced_combined_week24"].min(),
    "to",
    sensitivity_table["Advanced_combined_week24"].max(),
)

for column in [
    "Weeks_1_8_benefit",
    "Weeks_9_16_benefit",
    "Weeks_17_24_benefit",
]:
    print(
        column,
        sensitivity_table[column].min(),
        "to",
        sensitivity_table[column].max(),
    )

print("\nAdaptive selected actions:")
print(adaptive_table["Chosen_action"].value_counts())

print("\nDONE.")

# ============================================================
# Requirements - import numpy, matplotlib, and pandas
# ============================================================
# Results
# ============================================================
[calibration_results.xls](https://github.com/user-attachments/files/34400710/calibration_results.xls)
State,Target_4week_pct,Model_4week_pct,Absolute_error
Earlier,-0.29,-0.3190803578480469,0.02908035784804691
Advanced,-3.7,-3.677259596248536,0.022740403751464022


