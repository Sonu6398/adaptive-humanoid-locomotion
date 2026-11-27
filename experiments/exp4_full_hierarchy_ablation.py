import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from controllers.alip_drs_planner import ALIPDRSPlanner
from controllers.low_level_controller import LowLevelWholeBodyController
from simulation.drs_profiles import DynamicSupportSurface
from src.rl_meta_controller import (
    RLMetaControllerPolicy,
    evaluate_policy_episode,
    train_stochastic_policy_gradient,
)


def simulate_full_body_task_tracking(trained_policy: RLMetaControllerPolicy, num_steps: int = 12, dt: float = 0.005):
    """
    Simulates the complete 3-layer framework (RL Meta-Controller -> Bezier Pattern Planner
    -> Low-Level IO-QP Controller) to verify task-space tracking (Fig. 18 in Gao et al.)
    and narrow-walkway path tracking (Fig. 10 in Gao et al.).
    """
    planner = ALIPDRSPlanner(mass=46.1, nom_height=0.92, nom_t_step=0.4, step_width=0.2)
    low_level = LowLevelWholeBodyController(num_actuators=18, torque_limit=120.0)
    surface = DynamicSupportSurface(case="D")

    h_actual = np.zeros(18)
    h_actual[0] = 0.92
    dh_actual = np.zeros(18)

    p_sw_init = np.array([-0.05, 0.20, 0.0])
    p_sw_target = np.array([0.06, 0.20, 0.0])

    t_hist, h_des_hist, h_act_hist, tau_hist = [], [], [], []
    rng = np.random.default_rng(7)

    for k in range(num_steps):
        t_start = k * planner.T_step
        n_sub = int(round(planner.T_step / dt))
        sign = 1.0 if (k % 2 == 0) else -1.0
        p_sw_init = np.array([-0.04, sign * 0.20, 0.0])
        p_sw_target = np.array([0.05, sign * 0.20, 0.0])

        for i in range(n_sub):
            t = t_start + i * dt
            s = i / float(n_sub)
            dx_ws, dy_ws = surface.velocity(t)

            # RL Meta-Controller modulates desired CoM height and trunk pitch/roll
            pitch_dist = 0.03 * np.sin(2 * np.pi / 4.5 * t)
            H_target = 0.92 - trained_policy.theta[8] * abs(pitch_dist) / 0.03
            theta_torso_des = np.array([
                -0.04 * dy_ws * trained_policy.theta[2],
                -0.04 * dx_ws * trained_policy.theta[3],
            ])

            h_d = low_level.build_desired_task_vector(s, H_target, theta_torso_des, p_sw_init, p_sw_target)
            dh_d = np.zeros(18)
            ddh_d = np.zeros(18)

            tau_u, _ = low_level.compute_io_qp_torques(
                h_actual, dh_actual, h_d, dh_d, ddh_d, kp_scale=1.15, kd_scale=1.10
            )

            # Task-space closed-loop dynamics \ddot{h}_a = v + external surface/spring disturbance
            m_eff = np.array([46.1, 3.5, 3.5, 2.0, 3.2, 3.2, 3.2, 0.5, 0.5, 0.5] + [1.0] * 8)
            dist_accel = np.zeros(18)
            dist_accel[0] = 0.12 * np.sin(2 * np.pi / 0.4 * t)   # Heel-spring vertical oscillation
            dist_accel[1] = 0.15 * dy_ws                         # Lateral sway coupling on trunk roll
            dist_accel[2] = 0.15 * dx_ws                         # Sagittal sway coupling on trunk pitch
            dist_accel[4:7] = rng.normal(0.0, 0.05, size=3)

            ddh_actual = (tau_u / m_eff) + dist_accel
            dh_actual = dh_actual + dt * ddh_actual
            h_actual = h_actual + dt * dh_actual

            t_hist.append(t)
            h_des_hist.append(h_d.copy())
            h_act_hist.append(h_actual.copy())
            tau_hist.append(tau_u.copy())

    return (
        np.array(t_hist),
        np.array(h_des_hist),
        np.array(h_act_hist),
        np.array(tau_hist),
    )


WALKWAY_HALF_WIDTH = 0.25  # m, as in Fig. 10 of Gao et al. (2025)


def simulate_narrow_walkway_tracking(controllers: dict, num_steps: int = 40, vx_des: float = 0.1):
    """
    Measured narrow-walkway test (cf. Fig. 10 of Gao et al., 2025). Every controller is run in
    the same episode loop as exp6 (Case D sway, 2.5 deg unknown pitch, unknown 5 kg payload,
    no push) and the CoM path is recorded in the deck frame.

    Note: unlike Gao et al., our planner has no outer-loop base-position feedback, so nothing
    actively pulls the robot back to the centreline; drift is reported as measured.

    controllers: {label: (policy, use_drs_compensation)}
    Returns {label: dict(t, x_dev, y_dev, fell, t_end, rms_lat, max_lat, t_out, rms_fwd)}.
    """
    out = {}
    for label, (policy, use_drs) in controllers.items():
        r = evaluate_policy_episode(
            policy, case="D", vx_des=vx_des, push_force_xy=(0.0, 0.0),
            num_steps=num_steps, use_drs_compensation=use_drs,
        )
        t = r["t"]
        com = r["com_deck"]
        x_dev = com[:, 0] - vx_des * t           # forward error vs. reference x = vx_des * t
        y_dev = com[:, 1] - com[0, 1]            # lateral offset from the starting centreline
        outside = np.nonzero(np.abs(y_dev) > WALKWAY_HALF_WIDTH)[0]
        out[label] = dict(
            t=t, x_dev=x_dev, y_dev=y_dev, fell=bool(r["fell"]), t_end=float(t[-1]),
            rms_lat=float(np.sqrt(np.mean(y_dev ** 2))),
            max_lat=float(np.max(np.abs(y_dev))),
            t_out=float(t[outside[0]]) if len(outside) else None,
            rms_fwd=float(np.sqrt(np.mean(x_dev ** 2))),
        )
    return out


if __name__ == "__main__":
    print("[1/3] Training RL Meta-Controller for Full-Hierarchy Evaluation...")
    trained_policy, _ = train_stochastic_policy_gradient(num_episodes=40, pop_size=10)
    fixed_drs_policy = RLMetaControllerPolicy(np.zeros(10))
    heuristic_reflex_policy = RLMetaControllerPolicy(
        np.array([0.12, 0.05, 0.08, 0.08, 0.05, 0.05, 0.15, 0.15, 0.02, 0.02])
    )

    print("[2/3] Simulating Low-Level IO-QP Task-Space Tracking & Narrow Walkway Navigation...")
    t_ll, h_des, h_act, tau_u = simulate_full_body_task_tracking(trained_policy)
    walkway = simulate_narrow_walkway_tracking({
        "Static ALIP (no DRS)": (fixed_drs_policy, False),
        "Fixed ALIP-DRS": (fixed_drs_policy, True),
        "Hand-tuned reflexes": (heuristic_reflex_policy, True),
        "RL meta-controller": (trained_policy, True),
    })
    styles = {
        "Static ALIP (no DRS)": dict(color="gray", ls="--"),
        "Fixed ALIP-DRS": dict(color="royalblue", ls="-."),
        "Hand-tuned reflexes": dict(color="darkorange", ls=":"),
        "RL meta-controller": dict(color="crimson", ls="-", lw=1.8),
    }
    for label, w in walkway.items():
        status = f"FELL at {w['t_end']:.2f} s" if w["fell"] else f"walked {w['t_end']:.1f} s"
        if w["t_out"] is not None:
            out = f"left walkway at {w['t_out']:.2f} s"
        else:
            out = "fell before leaving" if w["fell"] else "stayed on walkway"
        print(f"      {label:22s} {status:18s} {out:26s} RMS lat {w['rms_lat']:.3f} m  max lat {w['max_lat']:.3f} m  RMS fwd {w['rms_fwd']:.3f} m")

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    # Plot 1: CoM Height z_SC Tracking (matches Fig. 18 top-left in Gao et al.)
    axes[0, 0].plot(t_ll, h_des[:, 0], "r-", linewidth=1.8, label="Desired Trajectory (RL Adjusted)")
    axes[0, 0].plot(t_ll, h_act[:, 0], "k--", linewidth=1.3, label="Actual Trajectory (IO-QP)")
    axes[0, 0].set_title("Low-Level Tracking: CoM Height z_SC")
    axes[0, 0].set_ylabel("z_SC (m)")
    axes[0, 0].set_ylim(0.82, 0.98)
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Swing-Foot Clearance z_Sw Tracking (matches Fig. 18 in Gao et al.)
    axes[0, 1].plot(t_ll, h_des[:, 6], "r-", linewidth=1.8, label="Desired Bezier z_Sw")
    axes[0, 1].plot(t_ll, h_act[:, 6], "k--", linewidth=1.2, label="Actual z_Sw")
    axes[0, 1].set_title("Low-Level Tracking: Swing-Foot Clearance z_Sw")
    axes[0, 1].set_ylabel("z_Sw (m)")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Bounded Low-Level Joint Torques tau_u
    axes[0, 2].plot(t_ll, tau_u[:, 0], "b-", linewidth=1.4, label="Support Leg Vertical (Ch 0)")
    axes[0, 2].plot(t_ll, tau_u[:, 2], "g-", linewidth=1.4, label="Hip Pitch Torque (Ch 2)")
    axes[0, 2].axhline(120.0, color="r", linestyle=":", label="Torque Limit (+/-120 Nm)")
    axes[0, 2].axhline(-120.0, color="r", linestyle=":")
    axes[0, 2].set_title("Low-Level IO-QP Commanded Torques (Bounded)")
    axes[0, 2].set_ylabel("Torque (Nm)")
    axes[0, 2].legend(fontsize=8)
    axes[0, 2].grid(True, alpha=0.3)

    # Plot 4: Forward tracking error (measured)
    for label, w in walkway.items():
        axes[1, 0].plot(w["t"], w["x_dev"], label=label, **styles[label])
    axes[1, 0].axhline(0.0, color="k", lw=0.8)
    axes[1, 0].set_title("Walkway (measured): forward error x - v_des*t")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Forward error (m)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 5: Lateral position inside the +/-0.25 m walkway (measured)
    axes[1, 1].axhspan(-WALKWAY_HALF_WIDTH, WALKWAY_HALF_WIDTH, color="skyblue", alpha=0.35, label="Walkway (+/-0.25 m)")
    for label, w in walkway.items():
        axes[1, 1].plot(w["t"], w["y_dev"], label=label, **styles[label])
    axes[1, 1].set_title("Walkway (measured): lateral offset from centreline")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("y offset (m)")
    axes[1, 1].legend(loc="upper left", fontsize=7.5)
    axes[1, 1].grid(True, alpha=0.3)

    # Plot 6: RMS lateral error per controller (measured). A controller that fell has no
    # bar: its RMS covers only the seconds before the fall and is not comparable.
    labels = list(walkway)
    vals = [0.0 if walkway[k]["fell"] else walkway[k]["rms_lat"] for k in labels]
    bars = axes[1, 2].bar([k.replace(" ", "\n", 1) for k in labels], vals,
                          color=[styles[k]["color"] for k in labels], width=0.55)
    for bar, k in zip(bars, labels):
        w = walkway[k]
        note = f"fell at {w['t_end']:.1f} s\n(no bar)" if w["fell"] else f"{w['rms_lat']:.3f} m"
        axes[1, 2].text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.005, note, ha="center", fontsize=8.5)
    axes[1, 2].set_title("Walkway: RMS lateral error (Case D, measured)")
    axes[1, 2].set_ylabel("RMS lateral error (m)")
    axes[1, 2].set_ylim(0.0, max(vals) * 1.35 + 0.02)
    axes[1, 2].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_img = os.path.join("results", "exp4_full_hierarchy_ablation.png")
    plt.savefig(out_img, dpi=200)
    print(f"[SUCCESS] Saved Full-Hierarchy & Ablation plot to {out_img}")

    out_csv = os.path.join("results", "exp4_walkway_metrics.csv")
    with open(out_csv, "w") as f:
        f.write("controller,fell,time_walked_s,left_walkway_at_s,rms_lateral_m,max_lateral_m,rms_forward_m\n")
        for label, w in walkway.items():
            t_out = "" if w["t_out"] is None else f"{w['t_out']:.2f}"
            f.write(f"{label},{w['fell']},{w['t_end']:.2f},{t_out},{w['rms_lat']:.4f},{w['max_lat']:.4f},{w['rms_fwd']:.4f}\n")
    print(f"[SUCCESS] Saved measured walkway metrics to {out_csv}")
    # Push-tolerance comparison: experiments/exp6_measured_evaluation.py (results/measured_metrics.csv).
