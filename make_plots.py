"""
make_plots.py - generates every figure in the report, straight from the project code.

Run:   python make_plots.py          (needs:  pip install matplotlib numpy)

Inputs : config.py, physics.py, table.py  (the same code the game runs)
Outputs: figures/figure1_rolling_friction.png   simulated vs analytic rolling to a stop
         figures/figure2_collision_angles.png   exit angles and speeds vs cut angle, code vs theory
         figures/figure3_energy_exchange.png    kinetic energy of cue / object balls through one shot
         figures/figure4_trajectories.png       top-down paths of every ball in that shot
         figures/figure5_timestep_fix.png       exit-angle error vs step size, before and after the fix
         and a short numeric summary printed to the terminal (use it in the captions).

Every figure is saved with plt.savefig(..., dpi=200) - no screenshots.
"""
import math
import os

import matplotlib
matplotlib.use("Agg")                       # draw to files only, no window/toolbar
import matplotlib.pyplot as plt             # noqa: E402
import numpy as np                          # noqa: E402
from matplotlib.patches import Circle, Rectangle   # noqa: E402

import config                               # noqa: E402
import physics as ph                        # noqa: E402
import table as tbl                         # noqa: E402

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
D, R = config.BALL_DIAMETER, config.BALL_RADIUS
BALL_MASS_KG = 0.17                         # typical pool ball (~6 oz); only used to express energy in joules
IN_TO_M = 0.0254

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12, "axes.labelsize": 12, "axes.titlesize": 12, "legend.fontsize": 11,
    "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 2,
})
C_SIM, C_THEORY, C_A, C_B = "tab:blue", "black", "tab:orange", "tab:green"


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


@__import__("contextlib").contextmanager
def no_friction():
    old = tbl.DECEL
    tbl.DECEL = 0.0
    try:
        yield
    finally:
        tbl.DECEL = old


# ----------------------------------------------------------------------------
# Figure 1: rolling friction
# ----------------------------------------------------------------------------
def figure1():
    v0 = ph.mph_to_ips(1.2)                                     # slow enough to stop on the table
    t = tbl.Table(0)
    t.balls = [tbl.Ball(0, 10.0, 25.0, v0, 0.0)]
    rep = tbl.ShotReport()
    dt = 1 / 1000
    ts, speeds, dists = [0.0], [v0], [0.0]
    while t.any_moving():
        t.step(dt, rep)
        ts.append(ts[-1] + dt)
        speeds.append(t.cue.speed)
        dists.append(t.cue.x - 10.0)
    ts, speeds, dists = map(np.array, (ts, speeds, dists))
    a = config.DECEL
    t_stop = v0 / a
    v_th = np.maximum(v0 - a * ts, 0.0)
    x_th = np.where(ts < t_stop, v0 * ts - 0.5 * a * ts ** 2, v0 ** 2 / (2 * a))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(ts, ph.ips_to_mph(v_th), color=C_THEORY, label="analytic  $v_0 - \\mu g t$")
    ax1.plot(ts[::150], ph.ips_to_mph(speeds[::150]), "o", color=C_SIM, label="simulation")
    ax1.set(xlabel="time (s)", ylabel="ball speed (mph)")
    ax1.legend()
    ax2.plot(ts, x_th, color=C_THEORY, label="analytic  $v_0 t - \\frac{1}{2}\\mu g t^2$")
    ax2.plot(ts[::150], dists[::150], "o", color=C_SIM, label="simulation")
    ax2.set(xlabel="time (s)", ylabel="distance rolled (in)")
    ax2.legend()
    save(fig, "figure1_rolling_friction.png")
    print("  Fig1: v0 = %.2f mph; stop distance sim %.2f in vs theory %.2f in; stop time sim %.2f s vs theory %.2f s; "
          "max speed error %.3f mph" % (ph.ips_to_mph(v0), dists[-1], v0 ** 2 / (2 * a), ts[-1], t_stop,
                                         np.max(np.abs(ph.ips_to_mph(speeds - v_th)))))


# ----------------------------------------------------------------------------
# Figure 2: collision exit angles and speeds vs cut angle
# ----------------------------------------------------------------------------
def figure2():
    v = 100.0
    phis = np.arange(0, 86, 5)
    obj_dev, cue_dev, obj_spd, cue_spd, e_frac = [], [], [], [], []
    for p in phis:
        pr = math.radians(p)
        r = ph.predict_collision((0, 0), (v, 0), (D * math.cos(pr), D * math.sin(pr)), (0, 0))
        obj_dev.append(abs((r.angle2 + 180) % 360 - 180))
        cue_dev.append(abs((r.angle1 + 180) % 360 - 180) if r.angle1 is not None else 90.0)
        obj_spd.append(r.speed2 / v)
        cue_spd.append(r.speed1 / v)
        e_frac.append((r.speed1 ** 2 + r.speed2 ** 2) / v ** 2)
    fine = np.linspace(0, 85, 200)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    ax1.plot(fine, fine, color=C_A, label="object ball (theory)")
    ax1.plot(fine, 90 - fine, color=C_B, label="cue ball (theory)")
    ax1.plot(phis, obj_dev, "o", color=C_A, label="object ball (code)")
    ax1.plot(phis, cue_dev, "s", color=C_B, label="cue ball (code)")
    ax1.set(xlabel="cut angle $\\phi$ between cue path and line of centers (deg)",
            ylabel="exit angle from original path (deg)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax2.plot(fine, np.cos(np.radians(fine)), color=C_A, label="object $\\cos\\phi$ (theory)")
    ax2.plot(fine, np.sin(np.radians(fine)), color=C_B, label="cue $\\sin\\phi$ (theory)")
    ax2.plot(phis, obj_spd, "o", color=C_A, label="object ball (code)")
    ax2.plot(phis, cue_spd, "s", color=C_B, label="cue ball (code)")
    ax2.plot(phis, e_frac, "^", color="tab:red", label="total KE / initial KE (code)")
    ax2.set(xlabel="cut angle $\\phi$ (deg)", ylabel="exit speed / incoming speed")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    save(fig, "figure2_collision_angles.png")
    print("  Fig2: max |code - theory| object angle %.2e deg, cue angle %.2e deg; KE fraction range %.6f-%.6f"
          % (max(abs(np.array(obj_dev) - phis)), max(abs(np.array(cue_dev) - (90 - phis))), min(e_frac), max(e_frac)))


# ----------------------------------------------------------------------------
# Figures 3 and 4: one real shot, recorded step by step with the game's own step rule
# ----------------------------------------------------------------------------
def demo_shot(strength=1.8):
    """Seed-searched shot: aim a bit off-center at the nearest ball so the cue ball hits and deflects."""
    for seed in range(200):
        t = tbl.Table(seed)
        cue = t.cue
        nearest = min(t.balls[1:], key=lambda b: math.hypot(b.x - cue.x, b.y - cue.y))
        angle = ph.vector_to_angle(nearest.x - cue.x, nearest.y - cue.y) + 6.0
        pred = t.predict_cue_path(angle, strength)
        if pred.target is nearest and pred.collision is not None and math.hypot(nearest.x - cue.x, nearest.y - cue.y) > 15:
            return seed, angle, strength
    raise RuntimeError("no demo shot found")


def record_shot(seed, angle, strength):
    t = tbl.Table(seed)
    start = [(b.number, b.x, b.y) for b in t.balls]
    t.hit_cue_ball(strength, angle)
    rep = tbl.ShotReport()
    time = 0.0
    log = {"t": [], "pos": [], "ke_cue": [], "ke_obj": [], "collisions": [], "rails": []}
    last_col = None
    n = 0
    while t.any_moving() and time < 60:
        vmax = t.max_speed()
        dt = min(config.MAX_DT, config.MAX_TRAVEL / vmax)
        prev = {b.number: (b.vx, b.vy) for b in t.balls if b.on_table}
        t.step(dt, rep)
        time += dt
        new_col = t.last_collision is not last_col
        if new_col:
            last_col = t.last_collision
            log["collisions"].append(time)
        else:                                                     # sign flip with no ball impact = rail bounce
            for b in t.balls:
                if b.on_table and b.number in prev:
                    pvx, pvy = prev[b.number]
                    if (pvx * b.vx < 0 or pvy * b.vy < 0) and b.moving:
                        log["rails"].append(time)
                        break
        n += 1
        if n % 4 == 0 or new_col:
            log["t"].append(time)
            log["pos"].append({b.number: (b.x, b.y) for b in t.balls})
            k = lambda b: 0.5 * BALL_MASS_KG * (b.speed * IN_TO_M) ** 2
            log["ke_cue"].append(k(t.cue) if t.cue.on_table else 0.0)
            log["ke_obj"].append(sum(k(b) for b in t.balls[1:] if b.on_table))
    return t, rep, start, log


def figure3_and_4():
    seed, angle, strength = demo_shot()
    t, rep, start, log = record_shot(seed, angle, strength)
    tt = np.array(log["t"])
    kc, ko = np.array(log["ke_cue"]), np.array(log["ke_obj"])
    tot = kc + ko

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.plot(tt, kc, color=C_SIM, label="cue ball")
    ax.plot(tt, ko, color=C_A, label="all object balls")
    ax.plot(tt, tot, color=C_THEORY, linestyle="--", label="total")
    for i, tc in enumerate(log["collisions"]):
        ax.axvline(tc, color="tab:red", alpha=0.5, linestyle=":", label="ball-ball collision" if i == 0 else None)
    for i, tr in enumerate(log["rails"]):
        ax.plot([tr], [np.interp(tr, tt, tot)], "v", color="tab:purple", markersize=8,
                label="rail bounce" if i == 0 else None)
    ax.set(xlabel="time (s)", ylabel="kinetic energy (J)")
    ax.legend()
    save(fig, "figure3_energy_exchange.png")
    rises = np.diff(tot)
    print("  Fig3: shot seed=%d angle=%.1f deg strength=%.1f; first contact ball %s; %d ball-ball collisions, "
          "%d rail bounces; total KE %.3f J -> %.1e J; largest sample-to-sample rise %.2e J"
          % (seed, angle, strength, rep.first_contact, len(log["collisions"]), len(log["rails"]),
             tot[0], tot[-1], rises.max()))

    # ---- Figure 4: trajectories
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.add_patch(Rectangle((0, 0), config.TABLE_LENGTH, config.TABLE_WIDTH, fill=False, edgecolor="black", linewidth=2))
    for px, py, pr in t.pockets:
        ax.add_patch(Circle((px, py), pr, color="black"))
    paths = {n: np.array([p[n] for p in log["pos"]]) for n in log["pos"][0]}
    palette = iter(["tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:pink", "tab:olive", "tab:cyan"])
    for n, x0, y0 in start:
        path = paths[n]
        length = float(np.sum(np.hypot(*np.diff(path, axis=0).T))) if len(path) > 1 else 0.0
        moved = length > 1.0
        if moved:
            color = "tab:blue" if n == 0 else next(palette)
            line, = ax.plot(path[:, 0], path[:, 1], "-", color=color, label="cue ball" if n == 0 else "ball %d" % n)
            ax.add_patch(Circle((x0, y0), R, fill=False, edgecolor=line.get_color(), linewidth=1.5))
            ax.add_patch(Circle(path[-1], R, color=line.get_color(), alpha=0.6))
        else:
            ax.add_patch(Circle((x0, y0), R, facecolor="lightgray", edgecolor="gray"))
    ax.set_xlim(-4, config.TABLE_LENGTH + 4)
    ax.set_ylim(config.TABLE_WIDTH + 4, -4)                     # y points down, like the game window
    ax.set_aspect("equal")
    ax.set(xlabel="x position (in)", ylabel="y position (in)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4)
    save(fig, "figure4_trajectories.png")
    moved = [n for n, p in paths.items() if len(p) > 1 and np.sum(np.hypot(*np.diff(p, axis=0).T)) > 1.0]
    print("  Fig4: balls that moved: %s; shot lasted %.1f s" % (moved, tt[-1]))


# ----------------------------------------------------------------------------
# Figure 5: why the engine rewinds to the instant of contact
# ----------------------------------------------------------------------------
class NaiveTable(tbl.Table):
    """The ORIGINAL collision resolver, kept only for this comparison: it notices a collision after the
    balls overlap and computes the line of impact from the overlapped positions."""

    def _collide(self, a, b, report, dt):
        dx, dy = b.x - a.x, b.y - a.y
        dist = math.hypot(dx, dy) or 1e-9
        nx, ny = dx / dist, dy / dist
        push = (D - dist) / 2
        a.x -= nx * push
        a.y -= ny * push
        b.x += nx * push
        b.y += ny * push
        if (a.vx - b.vx) * nx + (a.vy - b.vy) * ny <= 0:
            return
        res = ph.predict_collision((a.x, a.y), (a.vx, a.vy), (b.x, b.y), (b.vx, b.vy))
        a.vx, a.vy = res.v1
        b.vx, b.vy = res.v2
        self.last_collision = (a.number, b.number, res)


def exit_angle_error(table_cls, v, offset, dt):
    with no_friction():
        t = table_cls(0)
        t.balls = [tbl.Ball(0, 20, 25, v, 0.0), tbl.Ball(5, 40, 25 + offset)]
        rep = tbl.ShotReport()
        n = 0
        while t.last_collision is None and n < 50000:
            t.step(dt, rep)
            n += 1
        for _ in range(5):
            t.step(dt, rep)
    ob = t.balls[1]
    return math.degrees(math.atan2(ob.vy, ob.vx)) - math.degrees(math.asin(offset / D))


def figure5():
    v, offset = 158.0, 1.0                                      # 9 mph, 1 in off-center hit
    dts = [1 / 60, 1 / 120, 1 / 240, 1 / 480, 1 / 960, 1 / 1920, 1 / 3840]
    naive = [abs(exit_angle_error(NaiveTable, v, offset, dt)) for dt in dts]
    fixed = [abs(exit_angle_error(tbl.Table, v, offset, dt)) for dt in dts]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.semilogx(dts, naive, "o-", color="tab:red", label="before: resolve at overlapped positions")
    ax.semilogx(dts, fixed, "s-", color=C_SIM, label="after: rewind to instant of contact")
    ax.axvline(config.MAX_TRAVEL / v, color="gray", linestyle=":", label="step the game uses at this speed")
    ax.set(xlabel="physics time step (s)", ylabel="object-ball exit-angle error (deg)")
    ax.legend()
    save(fig, "figure5_timestep_fix.png")
    print("  Fig5: error (deg) by step size [1/60 ... 1/3840 s]")
    print("        before:", " ".join("%.2f" % e for e in naive))
    print("        after: ", " ".join("%.4f" % e for e in fixed))


if __name__ == "__main__":
    figure1()
    figure2()
    figure3_and_4()
    figure5()
