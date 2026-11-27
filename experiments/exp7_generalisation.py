"""
Experiment 7: Generalisation to unseen floor motions, over several training seeds.

Question: does an RL meta-controller trained on randomised floor motions keep its
advantage on floor motions it never saw in training? And how much do results vary
across training seeds?

Training (RL-randomised): each iteration samples scenarios from the TRAIN cases
(A, B, C, F) with random sway amplitude/phase offsets, unknown payload and surface pitch.
The original single-scenario policy (RL-D-only, trained on Case D as in exp3/exp6) is
included for comparison; note that Case D is in-distribution for it.

Test: every case at nominal settings (5 kg payload, 2.5 deg pitch, push at 1.6 s, as in
exp6). HELD-OUT cases D, E and NONPERIODIC never appear in randomised training.
  - largest push survived (same method as exp6: 350:180 direction, 20 N steps, stop at
    first fall)
  - no-push survival rate over N_RANDOM randomised conditions per case (amplitude, phase,
    payload, pitch drawn from a wider range than training)

Every number is computed by running the simulator. RL rows are mean +/- std over SEEDS.

Run from the repository root:
    python experiments/exp7_generalisation.py
"""

import csv
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from multiprocessing import Pool

import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rl_meta_controller import (
    RLMetaControllerPolicy,
    evaluate_policy_episode,
    train_stochastic_policy_gradient,
)

TRAIN_CASES = ["A", "B", "C", "F"]
HELDOUT_CASES = ["D", "E", "NONPERIODIC"]
ALL_CASES = TRAIN_CASES + HELDOUT_CASES
SEEDS = [0, 1, 2, 3, 4]
N_RANDOM = 20
PUSH_DIR = np.array([350.0, 180.0]) / 350.0
PUSH_STEP_N = 20
PUSH_MAX_N = 800
HAND_TUNED_THETA = np.array([0.12, 0.05, 0.08, 0.08, 0.05, 0.05, 0.15, 0.15, 0.02, 0.02])
N_WORKERS = 16  # shared server: keep this modest

TRAIN_ITERS = 60
SCENARIOS_PER_EVAL = 2


def train_scenario(rng):
    """Randomised training scenario (train cases only)."""
    return dict(
        case=str(rng.choice(TRAIN_CASES)),
        surface_delta_A=float(rng.uniform(-0.01, 0.02)),
        surface_delta_t=float(rng.uniform(0.0, 6.0)),
        unknown_payload_kg=float(rng.uniform(0.0, 8.0)),
        surface_pitch_deg=float(rng.uniform(0.0, 3.5)),
    )


def test_condition(rng, case):
    """Randomised no-push test condition; wider than training (amplitude, payload, pitch)."""
    return dict(
        case=case,
        surface_delta_A=float(rng.uniform(-0.01, 0.03)),
        surface_delta_t=float(rng.uniform(0.0, 6.0)),
        unknown_payload_kg=float(rng.uniform(0.0, 10.0)),
        surface_pitch_deg=float(rng.uniform(0.0, 4.0)),
    )


def max_push_survived(theta, case):
    policy = RLMetaControllerPolicy(np.array(theta))
    best = None
    for f in range(0, PUSH_MAX_N + 1, PUSH_STEP_N):
        push = (float(f * PUSH_DIR[0]), float(f * PUSH_DIR[1]))
        if evaluate_policy_episode(policy, case=case, push_force_xy=push)["fell"]:
            break
        best = f
    return best  # None = falls with no push


def survival_rate(theta, case):
    policy = RLMetaControllerPolicy(np.array(theta))
    rng = np.random.default_rng(1000 + ALL_CASES.index(case))  # same conditions for all controllers
    ok = 0
    for _ in range(N_RANDOM):
        cond = test_condition(rng, case)
        ok += not evaluate_policy_episode(policy, push_force_xy=(0.0, 0.0), **cond)["fell"]
    return ok / N_RANDOM


def train_job(args):
    kind, seed = args
    if kind == "RL-D-only":
        pol, curve = train_stochastic_policy_gradient(num_episodes=40, pop_size=10, seed=seed)
    else:
        pol, curve = train_stochastic_policy_gradient(
            num_episodes=TRAIN_ITERS, pop_size=10, seed=seed,
            scenario_fn=train_scenario, scenarios_per_eval=SCENARIOS_PER_EVAL,
        )
    return kind, seed, pol.theta.copy(), curve


def eval_job(args):
    name, seed, theta, case = args
    return name, seed, case, max_push_survived(theta, case), survival_rate(theta, case)


def fmt(vals):
    """mean +/- std of a list that may contain None (= falls without push)."""
    if any(v is None for v in vals):
        n_none = sum(v is None for v in vals)
        rest = [v for v in vals if v is not None]
        if not rest:
            return "falls w/o push"
        return f"{np.mean(rest):.0f}±{np.std(rest):.0f} ({n_none}/{len(vals)} fall w/o push)"
    if len(vals) == 1:
        return f"{vals[0]:.0f}"
    return f"{np.mean(vals):.0f}±{np.std(vals):.0f}"


def main():
    os.makedirs("results", exist_ok=True)

    print(f"[1/3] Training RL-D-only and RL-randomised for seeds {SEEDS} ({N_WORKERS} workers)...")
    jobs = [(k, s) for k in ("RL-D-only", "RL-randomised") for s in SEEDS]
    with Pool(N_WORKERS) as pool:
        trained = pool.map(train_job, jobs)
    for kind, seed, theta, curve in trained:
        print(f"      {kind:14s} seed {seed}: reward {curve[0]:7.1f} -> {curve[-1]:7.1f}  theta={np.round(theta, 3).tolist()}")

    controllers = [("Fixed ALIP-DRS", 0, np.zeros(10)), ("Hand-tuned", 0, HAND_TUNED_THETA)]
    controllers += [(kind, seed, theta) for kind, seed, theta, _ in trained]
    names = ["Fixed ALIP-DRS", "Hand-tuned", "RL-D-only", "RL-randomised"]

    print(f"[2/3] Evaluating {len(controllers)} controllers x {len(ALL_CASES)} cases...")
    jobs = [(n, s, t, c) for n, s, t in controllers for c in ALL_CASES]
    with Pool(N_WORKERS) as pool:
        res = pool.map(eval_job, jobs)

    rows_path = os.path.join("results", "exp7_generalisation_raw.csv")
    with open(rows_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["controller", "seed", "case", "held_out_for_randomised_rl", "max_push_survived_N", "nopush_survival_rate"])
        for n, s, c, mp, sr in res:
            w.writerow([n, s, c, c in HELDOUT_CASES, "" if mp is None else mp, f"{sr:.2f}"])
    print(f"[SUCCESS] Saved per-seed results to {rows_path}")

    table = {(n, c): ([], []) for n in names for c in ALL_CASES}
    for n, s, c, mp, sr in res:
        table[(n, c)][0].append(mp)
        table[(n, c)][1].append(sr)

    summary_path = os.path.join("results", "exp7_generalisation_summary.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["controller"] + [f"{c}{'*' if c in HELDOUT_CASES else ''} max push (N)" for c in ALL_CASES]
                   + [f"{c}{'*' if c in HELDOUT_CASES else ''} survival" for c in ALL_CASES])
        for n in names:
            w.writerow([n] + [fmt(table[(n, c)][0]) for c in ALL_CASES]
                       + [f"{np.mean(table[(n, c)][1]):.2f}" for c in ALL_CASES])
    print(f"[SUCCESS] Saved summary to {summary_path}  (* = held out from randomised training)")

    print("\n      Largest push survived (N), mean±std over seeds; * = held out")
    print("      " + f"{'':16s}" + "".join(f"{c + ('*' if c in HELDOUT_CASES else ''):>16s}" for c in ALL_CASES))
    for n in names:
        print("      " + f"{n:16s}" + "".join(f"{fmt(table[(n, c)][0]):>16s}" for c in ALL_CASES))
    print(f"\n      No-push survival rate over {N_RANDOM} randomised conditions (mean over seeds)")
    for n in names:
        print("      " + f"{n:16s}" + "".join(f"{np.mean(table[(n, c)][1]):>14.2f}" for c in ALL_CASES))

    print("[3/3] Plotting...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    colors = {"Fixed ALIP-DRS": "royalblue", "Hand-tuned": "darkorange",
              "RL-D-only": "gray", "RL-randomised": "crimson"}
    x = np.arange(len(ALL_CASES))
    width = 0.2
    for i, n in enumerate(names):
        means, stds = [], []
        for c in ALL_CASES:
            v = [0 if m is None else m for m in table[(n, c)][0]]
            means.append(np.mean(v))
            stds.append(np.std(v))
        axes[0].bar(x + (i - 1.5) * width, means, width, yerr=stds, capsize=2, color=colors[n], label=n)
        axes[1].bar(x + (i - 1.5) * width, [np.mean(table[(n, c)][1]) for c in ALL_CASES], width, color=colors[n], label=n)
    labels = [c + ("*" if c in HELDOUT_CASES else "") for c in ALL_CASES]
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.axvspan(len(TRAIN_CASES) - 0.5, len(ALL_CASES) - 0.5, color="khaki", alpha=0.3)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_title(f"Largest push survived (mean ± std over {len(SEEDS)} seeds; 0 = falls without push)")
    axes[0].set_ylabel("Push magnitude (N)")
    axes[0].set_ylim(0, 440)
    axes[0].legend(fontsize=8, ncol=4, loc="upper left")
    axes[1].set_title(f"No-push survival over {N_RANDOM} randomised conditions per case")
    axes[1].set_ylabel("Survival rate")
    axes[1].set_ylim(0, 1.05)
    fig.suptitle("exp7: generalisation (shaded, * = cases held out from randomised training)")
    plt.tight_layout()
    out = os.path.join("results", "exp7_generalisation.png")
    plt.savefig(out, dpi=200)
    print(f"[SUCCESS] Saved plot to {out}")


if __name__ == "__main__":
    main()
