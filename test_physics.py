"""
test_physics.py - Verify step: every check the project makes, in one runnable file.

Run:   python test_physics.py          (no pygame needed, no pytest needed)
  or:  pytest test_physics.py          (also works if you have pytest)

Inputs : the project modules (config.py, physics.py, table.py, rules.py).
Outputs: a PASS/FAIL table in the terminal and verify_results.md (a Markdown table
         with the columns the report template asks for: check | I expected | code gave | ?).

Three layers of checks, from smallest to largest:
  PHYSICS  pure collision/unit functions vs. hand calculations and conservation laws
  ENGINE   the time-stepping simulation vs. analytic answers (rolling stop, rail bounce,
           pockets, no tunnelling, time-step convergence, random-layout validity)
  RULES    foul / group / 8-ball logic, tested both with synthetic ShotReports (to isolate
           the rules) and with real simulated shots (end to end)
"""
import math
import os
import random
import sys
from contextlib import contextmanager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config                      # noqa: E402
import physics as ph               # noqa: E402
import rules                       # noqa: E402
import table as tbl                # noqa: E402

D = config.BALL_DIAMETER
R = config.BALL_RADIUS

# ----------------------------------------------------------------------------
# tiny test framework: each check returns (expected_text, got_text, passed_bool)
# ----------------------------------------------------------------------------
REGISTRY = []


def check(group, name):
    def deco(fn):
        REGISTRY.append((group, name, fn))
        return fn
    return deco


@contextmanager
def no_friction():
    """Temporarily switch off rolling resistance in the engine (to test pure collisions)."""
    old = tbl.DECEL
    tbl.DECEL = 0.0
    try:
        yield
    finally:
        tbl.DECEL = old


def ke(vs):
    return sum(0.5 * (v[0] ** 2 + v[1] ** 2) for v in vs)


def dev(angle):
    """Smallest absolute angular difference from 0 deg, in degrees."""
    return abs((angle + 180.0) % 360.0 - 180.0)


def angdiff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def single_ball_table(x, y, vx=0.0, vy=0.0, others=()):
    """A table holding the cue ball plus any extra (number, x, y) balls; no random layout."""
    t = tbl.Table(0)
    t.balls = [tbl.Ball(0, x, y, vx, vy)] + [tbl.Ball(n, bx, by) for n, bx, by in others]
    return t


# ============================================================================
# PHYSICS: pure functions
# ============================================================================
@check("PHYSICS", "Energy conserved in 5000 random equal-mass collisions")
def _():
    rng = random.Random(1)
    worst = 0.0
    for _ in range(5000):
        a = rng.uniform(0, 2 * math.pi)
        p2 = (D * math.cos(a), D * math.sin(a))
        v1 = (rng.uniform(-300, 300), rng.uniform(-300, 300))
        v2 = (rng.uniform(-300, 300), rng.uniform(-300, 300))
        r = ph.predict_collision((0, 0), v1, p2, v2)
        k0, k1 = ke([v1, v2]), ke([r.v1, r.v2])
        worst = max(worst, abs(k1 - k0) / max(k0, 1e-12))
    return "max relative KE change < 1e-9", "max = %.2e" % worst, worst < 1e-9


@check("PHYSICS", "Momentum conserved in 5000 random equal-mass collisions")
def _():
    rng = random.Random(2)
    worst = 0.0
    for _ in range(5000):
        a = rng.uniform(0, 2 * math.pi)
        p2 = (D * math.cos(a), D * math.sin(a))
        v1 = (rng.uniform(-300, 300), rng.uniform(-300, 300))
        v2 = (rng.uniform(-300, 300), rng.uniform(-300, 300))
        r = ph.predict_collision((0, 0), v1, p2, v2)
        worst = max(worst, abs(v1[0] + v2[0] - r.v1[0] - r.v2[0]), abs(v1[1] + v2[1] - r.v1[1] - r.v2[1]))
    return "max |total momentum change| < 1e-9", "max = %.2e in/s" % worst, worst < 1e-9


@check("PHYSICS", "30 deg cut shot: object ball goes along line of centers, cue 90 deg away")
def _():
    phi = math.radians(30)
    r = ph.predict_collision((0, 0), (100, 0), (D * math.cos(phi), -D * math.sin(phi)), (0, 0))
    # object center is up-right of the cue (screen y is down), line of centers = 30 deg
    exp_obj, exp_cue = 30.0, 300.0      # cue leaves on the opposite side, 90 deg from object
    ok = angdiff(r.angle2, exp_obj) < 1e-6 and angdiff(r.angle1, exp_cue) < 1e-6
    return ("object %.0f deg, cue %.0f deg (90 deg apart)" % (exp_obj, exp_cue),
            "object %.2f deg, cue %.2f deg" % (r.angle2, r.angle1), ok)


@check("PHYSICS", "Cut-shot speeds: object v*cos(30), cue v*sin(30)")
def _():
    phi = math.radians(30)
    v = 100.0
    r = ph.predict_collision((0, 0), (v, 0), (D * math.cos(phi), D * math.sin(phi)), (0, 0))
    e1, e2 = v * math.sin(phi), v * math.cos(phi)
    ok = abs(r.speed1 - e1) < 1e-9 and abs(r.speed2 - e2) < 1e-9
    return "cue %.2f, object %.2f in/s" % (e1, e2), "cue %.2f, object %.2f in/s" % (r.speed1, r.speed2), ok


@check("PHYSICS", "Head-on shot: cue ball stops, object ball takes all the speed")
def _():
    r = ph.predict_collision((0, 0), (100, 0), (D, 0), (0, 0))
    ok = r.speed1 < 1e-9 and abs(r.speed2 - 100) < 1e-9 and r.angle1 is None
    return "cue 0 in/s (no angle), object 100 in/s", "cue %.2g, object %.2f in/s" % (r.speed1, r.speed2), ok


@check("PHYSICS", "Unequal masses (1 kg vs 3 kg, v=10, hand calc) -> v1=-5, v2=+5")
def _():
    r = ph.predict_collision((0, 0), (10, 0), (D, 0), (0, 0), m1=1, m2=3)
    ok = abs(r.v1[0] + 5) < 1e-9 and abs(r.v2[0] - 5) < 1e-9
    return "v1 = -5, v2 = +5", "v1 = %.3f, v2 = %.3f" % (r.v1[0], r.v2[0]), ok


@check("PHYSICS", "Balls moving apart are left alone (no phantom collision)")
def _():
    r = ph.predict_collision((0, 0), (-5, 0), (D, 0), (5, 0))
    ok = r.v1 == (-5, 0) and r.v2 == (5, 0)
    return "velocities unchanged", "v1=%s v2=%s" % (r.v1, r.v2), ok


@check("PHYSICS", "Angle convention: 0=right, 90=up, 225=down-left; round trip exact")
def _():
    ux, uy = ph.angle_to_vector(90)
    ok = abs(ux) < 1e-12 and abs(uy + 1) < 1e-12           # up on screen = negative y
    ok &= all(angdiff(ph.vector_to_angle(*ph.angle_to_vector(a)), a) < 1e-9 for a in range(0, 360))
    return "90 deg -> (0,-1); 360 angles round-trip", "90 deg -> (%.2g, %.2g)" % (ux, uy), ok


@check("PHYSICS", "Strength 0/5/10 -> 0/15/30 mph -> 0/264/528 in/s")
def _():
    got = [ph.strength_to_speed(s) for s in (0, 5, 10)]
    ok = got == [0.0, 264.0, 528.0] and abs(ph.ips_to_mph(got[2]) - 30.0) < 1e-12
    return "[0, 264, 528] in/s", str([round(g, 3) for g in got]) + " in/s", ok


# ============================================================================
# ENGINE: time stepping
# ============================================================================
@check("ENGINE", "Rolling friction: ball stops where v0^2/(2*mu*g) says (v0=20 in/s)")
def _():
    v0 = 20.0
    t = single_ball_table(10, 25, v0, 0)
    rep = tbl.ShotReport()
    dt, n = 1 / 1000, 0
    while t.any_moving() and n < 100000:
        t.step(dt, rep)
        n += 1
    dist = t.cue.x - 10
    exp_d, exp_t = v0 ** 2 / (2 * config.DECEL), v0 / config.DECEL
    ok = abs(dist - exp_d) / exp_d < 0.01 and abs(n * dt - exp_t) / exp_t < 0.02
    return ("%.2f in in %.2f s (+/-1%% dist, +/-2%% time)" % (exp_d, exp_t),
            "%.2f in in %.2f s" % (dist, n * dt), ok)


@check("ENGINE", "Rail bounce keeps 85% of the normal speed, tangential speed unchanged")
def _():
    with no_friction():
        t = single_ball_table(98.0, 25, 100.0, 40.0)
        rep = tbl.ShotReport()
        for _ in range(200):
            t.step(1 / 1000, rep)
    b = t.cue
    ok = abs(b.vx + 85.0) < 1e-6 and abs(b.vy - 40.0) < 1e-6
    return "vx=-85, vy=+40 in/s", "vx=%.3f, vy=%.3f in/s" % (b.vx, b.vy), ok


@check("ENGINE", "Engine collision conserves KE and momentum (friction off, measured just after impact)")
def _():
    with no_friction():
        t = single_ball_table(20, 25, 150.0, 0.0, others=[(5, 40, 25 + 1.0)])
        rep = tbl.ShotReport()
        k0 = ke([(b.vx, b.vy) for b in t.balls])
        px0, py0 = sum(b.vx for b in t.balls), sum(b.vy for b in t.balls)
        n = 0
        while t.last_collision is None and n < 5000:
            t.step(1 / 2000, rep)
            n += 1
        for _ in range(20):                                   # a few steps past impact, well before any rail
            t.step(1 / 2000, rep)
        k1 = ke([(b.vx, b.vy) for b in t.balls])
        px1, py1 = sum(b.vx for b in t.balls), sum(b.vy for b in t.balls)
    ok = abs(k1 - k0) / k0 < 1e-9 and abs(px1 - px0) < 1e-6 and abs(py1 - py0) < 1e-6 and rep.first_contact == 5
    return "KE and momentum unchanged; first contact = ball 5", \
        "dKE/KE = %.1e, dpx = %.1e, dpy = %.1e, contact = %s" % ((k1 - k0) / k0, px1 - px0, py1 - py0,
                                                                  rep.first_contact), ok


@check("ENGINE", "Engine's exit velocities match predict_collision at contact")
def _():
    with no_friction():
        t = single_ball_table(20, 25, 150.0, 0.0, others=[(5, 40, 25 + 1.0)])
        rep = tbl.ShotReport()
        while t.last_collision is None:
            t.step(1 / 2000, rep)
        _, _, res = t.last_collision
    ok = (abs(t.cue.vx - res.v1[0]) < 1e-9 and abs(t.balls[1].vy - res.v2[1]) < 1e-9)
    return "ball velocities == CollisionResult", "cue v=(%.2f,%.2f)" % (t.cue.vx, t.cue.vy), ok


@check("ENGINE", "Corner pocket captures a ball aimed at it (to pocket 0)")
def _():
    t = single_ball_table(20, 20, -100 / math.sqrt(2), -100 / math.sqrt(2))
    rep = tbl.ShotReport()
    for _ in range(3000):
        t.step(1 / 1000, rep)
        if t.cue.pocketed:
            break
    return "pocketed in pocket 0", "pocketed=%s, index=%s" % (t.cue.pocketed, t.cue.pocket_index), \
        t.cue.pocketed and t.cue.pocket_index == 0


@check("ENGINE", "Side pocket captures a ball rolled straight at it (pocket 1)")
def _():
    t = single_ball_table(50, 20, 0, -100)
    rep = tbl.ShotReport()
    for _ in range(3000):
        t.step(1 / 1000, rep)
        if t.cue.pocketed:
            break
    return "pocketed in pocket 1", "pocketed=%s, index=%s" % (t.cue.pocketed, t.cue.pocket_index), \
        t.cue.pocketed and t.cue.pocket_index == 1


@check("ENGINE", "Ball hitting the rail 6 in from a corner bounces (is NOT pocketed)")
def _():
    t = single_ball_table(6, 20, 0, -100)
    rep = tbl.ShotReport()
    for _ in range(400):
        t.step(1 / 1000, rep)
    return "not pocketed, moving away from top rail", "pocketed=%s, vy=%.1f" % (t.cue.pocketed, t.cue.vy), \
        (not t.cue.pocketed) and t.cue.vy > 0


@check("ENGINE", "No tunnelling: 50 max-strength (30 mph) shots at a ball all register contact")
def _():
    rng = random.Random(7)
    misses = 0
    for _ in range(50):
        g = rules.Game(seed=0)
        off = rng.uniform(-2.0, 2.0)                         # lateral offset of aim point (in)
        g.table.balls = [tbl.Ball(0, 10, 25), tbl.Ball(5, 60, 25)]
        aim = ph.vector_to_angle(60 - 10, (25 + off) - 25)
        g.shoot(10, aim)
        n = 0
        while g.state == rules.SIMULATING and n < 20000:
            g.update(1 / 60, 8.0)
            n += 1
        if g.report.first_contact != 5:
            misses += 1
    return "0 of 50 shots miss the ball", "%d of 50 missed" % misses, misses == 0


def exit_angle_error(v, b, dt):
    """Object-ball exit angle from the engine minus the geometric answer asin(b/D), in degrees."""
    with no_friction():
        t = single_ball_table(20, 25, v, 0.0, others=[(5, 40, 25 + b)])
        rep = tbl.ShotReport()
        n = 0
        while t.last_collision is None and n < 20000:
            t.step(dt, rep)
            n += 1
        for _ in range(5):
            t.step(dt, rep)
    ob = t.balls[1]
    return math.degrees(math.atan2(ob.vy, ob.vx)) - math.degrees(math.asin(b / D))


@check("ENGINE", "Impact geometry: object-ball exit angle = asin(offset/D) at the game's own step size")
def _():
    worst = 0.0
    for v in (158.0, 528.0):                                  # 9 mph and 30 mph
        dt = min(config.MAX_DT, config.MAX_TRAVEL / v)        # exactly what Game.update() uses
        for b in (0.25, 0.5, 1.0, 1.5, 2.0):
            worst = max(worst, abs(exit_angle_error(v, b, dt)))
    return "|exit angle error| < 0.1 deg for 10 shots", "worst = %.4f deg" % worst, worst < 0.1


@check("ENGINE", "Time-step convergence: 1/240 s step vs 1/3840 s reference after 1.0 s of play")
def _():
    def final_positions(dt, T=1.0):
        t = tbl.Table(3)
        cue = t.cue
        nearest = min(t.balls[1:], key=lambda b: math.hypot(b.x - cue.x, b.y - cue.y))
        t.hit_cue_ball(3, ph.vector_to_angle(nearest.x - cue.x, nearest.y - cue.y) + 8)
        for _ in range(int(round(T / dt))):
            t.step(dt, tbl.ShotReport())
        return [(b.x, b.y) for b in t.balls]
    ref, test = final_positions(1 / 3840), final_positions(1 / 240)
    err = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(ref, test))
    return "max ball position difference < 0.5 in (quarter ball diameter)", "max difference = %.3f in" % err, err < 0.5


@check("ENGINE", "Negative control: a coarse 1/60 s step is NOT good enough (why we sub-step)")
def _():
    def first_contact(dt, T=0.5):
        t = tbl.Table(3)
        cue = t.cue
        nearest = min(t.balls[1:], key=lambda b: math.hypot(b.x - cue.x, b.y - cue.y))
        t.hit_cue_ball(3, ph.vector_to_angle(nearest.x - cue.x, nearest.y - cue.y) + 8)
        rep = tbl.ShotReport()
        for _ in range(int(round(T / dt))):
            t.step(dt, rep)
        return rep.first_contact
    fine, coarse = first_contact(1 / 3840), first_contact(1 / 60)
    return "coarse step hits a different first ball than the fine step", \
        "fine step -> ball %s, coarse step -> ball %s" % (fine, coarse), fine != coarse


@check("ENGINE", "200 random layouts: 16 balls, none touching, none near rail/pocket, none pocketed")
def _():
    bad = 0
    for seed in range(200):
        t = tbl.Table(seed)
        ok = len(t.balls) == 16
        for i, a in enumerate(t.balls):
            ok &= not a.pocketed and R <= a.x <= config.TABLE_LENGTH - R and R <= a.y <= config.TABLE_WIDTH - R
            ok &= all(math.hypot(a.x - px, a.y - py) >= pr + R for px, py, pr in t.pockets)
            ok &= all(math.hypot(a.x - b.x, a.y - b.y) >= D + config.RANDOM_LAYOUT_GAP - 1e-9
                      for b in t.balls[i + 1:])
        bad += not ok
    return "0 bad layouts of 200", "%d bad" % bad, bad == 0


@check("ENGINE", "Placement rule: rails, pockets, and other balls are rejected; open cloth accepted")
def _():
    t = tbl.Table(1)
    t.cue.in_hand = True
    cases = [((0.5, 25), False), ((99.5, 25), False), ((50, 1.0), False), ((50, 1.2), False),
             ((2, 2), False), ((50, 25), True), ((10, 10), True)]
    t.balls[1].x, t.balls[1].y = 70, 25                      # park a ball to test overlap
    cases += [((70 + 1.0, 25), False), ((70 + D + 0.5, 25), True)]
    got = [t.placement_error(x, y) is None for (x, y), _ in cases]
    ok = got == [e for _, e in cases]
    return "reject, reject, reject, reject, reject, accept, accept, reject, accept", \
        ", ".join("accept" if g else "reject" for g in got), ok


@check("ENGINE", "Fuzz: 12 random games - balls stay on table, no deep overlaps, KE never rises")
def _():
    worst_overlap, worst_rise, outside = 0.0, 0.0, 0
    for s in range(12):
        g = rules.Game(seed=s)
        rr = random.Random(s)
        T = g.table
        orig = T.step

        def watched(dt, rep, T=T, orig=orig):
            nonlocal worst_overlap, worst_rise, outside
            k0 = sum(0.5 * b.speed ** 2 for b in T.balls if b.on_table)
            orig(dt, rep)
            live = [b for b in T.balls if b.on_table]
            k1 = sum(0.5 * b.speed ** 2 for b in live)
            worst_rise = max(worst_rise, (k1 - k0) / max(k0, 1e-9))
            for i, a in enumerate(live):
                if not (R - 1e-6 <= a.x <= config.TABLE_LENGTH - R + 1e-6 and
                        R - 1e-6 <= a.y <= config.TABLE_WIDTH - R + 1e-6):
                    outside += 1
                for b in live[i + 1:]:
                    worst_overlap = max(worst_overlap, D - math.hypot(a.x - b.x, a.y - b.y))
        T.step = watched
        for _turn in range(25):
            if g.state == rules.GAME_OVER:
                break
            if g.state == rules.PLACING:
                for _ in range(500):
                    if g.place_cue(rr.uniform(0, 100), rr.uniform(0, 50)):
                        break
            if g.needs_call():
                g.call_pocket(rr.randrange(6))
            g.shoot(rr.uniform(0.5, 10), rr.uniform(0, 360))
            n = 0
            while g.state == rules.SIMULATING and n < 5000:
                g.update(1 / 60, 8.0)
                n += 1
    ok = outside == 0 and worst_overlap < 0.6 and worst_rise < 1e-9
    return "0 steps outside; overlap < 0.6 in; no KE increase", \
        "outside=%d, max overlap=%.3f in, max KE rise=%.1e" % (outside, worst_overlap, worst_rise), ok


# ============================================================================
# RULES: synthetic ShotReports isolate the rule logic from the physics
# ============================================================================
def fresh(groups=None):
    g = rules.Game(seed=0)
    g.groups = list(groups) if groups else [None, None]
    g.current = 0
    g.state = rules.SIMULATING
    return g


def clear_group(g, group):
    for b in g.table.balls:
        if tbl.group_of_number(b.number) == group:
            b.pocketed = True


def finish(g, first, pocketed, pocket_of=None, rail=True, called=None, on8=None):
    for n in pocketed:
        g.table.balls[n].pocketed = True
    g.report = tbl.ShotReport(first_contact=first, pocketed=list(pocketed),
                              pocket_of=pocket_of or {}, rail_after_contact=rail)
    g.called_pocket = called
    g.shot_on_eight = g.needs_call() if on8 is None else on8
    g.end_shot()
    return g


def describe(g):
    if g.state == rules.GAME_OVER:
        return "game over, Player %d wins" % (g.winner + 1)
    return "P%d to shoot, state=%s, groups=%s" % (g.current + 1, g.state, g.groups)


@check("RULES", "Open table: pocketing a stripe legally assigns stripes and keeps the turn")
def _():
    g = finish(fresh(), first=12, pocketed=[12])
    return "P1 stripes, P2 solids, P1 shoots again", describe(g), \
        g.groups == ["stripes", "solids"] and g.current == 0 and g.state == rules.AIMING


@check("RULES", "Open table: solid AND stripe pocketed -> group of the ball hit first")
def _():
    g = finish(fresh(), first=3, pocketed=[3, 12])
    return "P1 solids", describe(g), g.groups[0] == "solids" and g.current == 0


@check("RULES", "Foul: cue ball hits nothing -> opponent gets ball in hand")
def _():
    g = finish(fresh(), first=None, pocketed=[], rail=False)
    return "P2 to place cue ball", describe(g) + ", in_hand=%s" % g.cue.in_hand, \
        g.current == 1 and g.state == rules.PLACING and g.cue.in_hand


@check("RULES", "Foul: scratch -> ball in hand; object balls stay down; groups NOT assigned")
def _():
    g = finish(fresh(), first=12, pocketed=[0, 12])
    ok = g.current == 1 and g.state == rules.PLACING and g.groups == [None, None] and g.table.balls[12].pocketed
    return "P2 ball in hand, table still open, ball 12 stays down", describe(g), ok


@check("RULES", "Foul: first ball hit is the wrong group")
def _():
    g = finish(fresh(["solids", "stripes"]), first=9, pocketed=[])
    return "foul, P2 ball in hand", describe(g), g.current == 1 and g.state == rules.PLACING


@check("RULES", "Foul: hitting the 8-ball first on an open table")
def _():
    g = finish(fresh(), first=8, pocketed=[])
    return "foul, P2 ball in hand", describe(g), g.current == 1 and g.state == rules.PLACING


@check("RULES", "Foul: after contact no ball pocketed and no rail touched")
def _():
    g = finish(fresh(["solids", "stripes"]), first=3, pocketed=[], rail=False)
    return "foul, P2 ball in hand", describe(g), g.current == 1 and g.state == rules.PLACING


@check("RULES", "No foul: own ball pocketed -> shooter keeps the turn")
def _():
    g = finish(fresh(["solids", "stripes"]), first=3, pocketed=[3])
    return "P1 shoots again", describe(g), g.current == 0 and g.state == rules.AIMING


@check("RULES", "No foul: only opponent's ball pocketed -> turn passes, NO ball in hand")
def _():
    g = finish(fresh(["solids", "stripes"]), first=3, pocketed=[11])
    return "P2 to shoot normally", describe(g), g.current == 1 and g.state == rules.AIMING


@check("RULES", "No foul: legal contact + rail but nothing pocketed -> turn passes")
def _():
    g = finish(fresh(["solids", "stripes"]), first=3, pocketed=[])
    return "P2 to shoot normally", describe(g), g.current == 1 and g.state == rules.AIMING


@check("RULES", "8-ball pocketed early (own balls remain) -> shooter loses")
def _():
    g = finish(fresh(["solids", "stripes"]), first=8, pocketed=[8], pocket_of={8: 0})
    return "Player 2 wins", describe(g), g.winner == 1


@check("RULES", "8-ball pocketed on an open table -> shooter loses")
def _():
    g = finish(fresh(), first=3, pocketed=[8], pocket_of={8: 0})
    return "Player 2 wins", describe(g), g.winner == 1


@check("RULES", "8-ball in the CALLED pocket, clean shot, group cleared -> shooter wins")
def _():
    g = fresh(["solids", "stripes"])
    clear_group(g, "solids")
    g = finish(g, first=8, pocketed=[8], pocket_of={8: 4}, called=4)
    return "Player 1 wins", describe(g), g.winner == 0


@check("RULES", "8-ball in the WRONG pocket -> shooter loses")
def _():
    g = fresh(["solids", "stripes"])
    clear_group(g, "solids")
    g = finish(g, first=8, pocketed=[8], pocket_of={8: 4}, called=2)
    return "Player 2 wins", describe(g), g.winner == 1


@check("RULES", "8-ball pocketed together with a scratch -> shooter loses")
def _():
    g = fresh(["solids", "stripes"])
    clear_group(g, "solids")
    g = finish(g, first=8, pocketed=[0, 8], pocket_of={8: 4}, called=4)
    return "Player 2 wins", describe(g), g.winner == 1


@check("RULES", "8-ball pocketed but another ball was hit first -> shooter loses (foul)")
def _():
    g = fresh(["solids", "stripes"])
    clear_group(g, "solids")
    g = finish(g, first=9, pocketed=[8], pocket_of={8: 4}, called=4)
    return "Player 2 wins", describe(g), g.winner == 1


@check("RULES", "Shooting at the 8 without calling a pocket is refused")
def _():
    g = rules.Game(seed=0)
    g.groups = ["solids", "stripes"]
    clear_group(g, "solids")
    g.state = rules.AIMING
    allowed = g.shoot(5, 0)
    return "shot refused, still AIMING", "shoot()=%s, state=%s" % (allowed, g.state), \
        (not allowed) and g.state == rules.AIMING


@check("RULES", "Strength 0 is refused (cue ball wouldn't move)")
def _():
    g = rules.Game(seed=0)
    allowed = g.shoot(0, 45)
    return "shot refused", "shoot()=%s, state=%s" % (allowed, g.state), (not allowed) and g.state == rules.AIMING


@check("RULES", "Ball in hand: illegal spots refused (state stays PLACING), legal spot accepted")
def _():
    g = finish(fresh(), first=None, pocketed=[], rail=False)
    bad = [g.place_cue(0.5, 25), g.place_cue(2, 2), g.place_cue(g.table.balls[3].x, g.table.balls[3].y)]
    still = g.state == rules.PLACING
    good = g.place_cue(50, 25) if g.table.placement_error(50, 25) is None else g.place_cue(30, 25)
    ok = (not any(bad)) and still and good and g.state == rules.AIMING and g.cue.on_table
    return "3 illegal refused, 1 legal accepted", "illegal=%s, legal=%s, state=%s" % (bad, good, g.state), ok


# ---- end-to-end: real simulated shots, rules judged from what the engine reports ----
def scene(layout, cue=(30, 30), groups=None):
    g = rules.Game(seed=0)
    g.table.balls = [tbl.Ball(0, *cue)] + [
        tbl.Ball(n, *layout[n]) if n in layout else tbl.Ball(n, 0, 0, pocketed=True) for n in range(1, 16)]
    if groups:
        g.groups = list(groups)
    return g


def play(g, strength, angle):
    g.shoot(strength, angle)
    n = 0
    while g.state == rules.SIMULATING and n < 20000:
        g.update(1 / 60, 8.0)
        n += 1


def aim(frm, to):
    return ph.vector_to_angle(to[0] - frm[0], to[1] - frm[1])


@check("RULES (end-to-end)", "Real shot: stripe 12 knocked into the corner -> stripes assigned, P1 continues")
def _():
    g = scene({12: (10, 10), 3: (60, 25), 8: (80, 10)})
    play(g, 6, aim((30, 30), (10, 10)))
    return "P1 stripes, P1 shoots again", describe(g), g.groups[0] == "stripes" and g.current == 0


@check("RULES (end-to-end)", "Real shot: cue ball rolls into empty space and stops -> foul")
def _():
    g = scene({3: (80, 10), 9: (70, 40), 8: (60, 10)})
    play(g, 0.3, 0)
    return "foul (no contact), P2 ball in hand", describe(g), g.current == 1 and g.state == rules.PLACING


@check("RULES (end-to-end)", "Real shot: slow tap of a ball that never reaches a rail -> foul")
def _():
    g = scene({3: (40, 30)}, groups=["solids", "stripes"])
    play(g, 0.25, 0)
    return "foul (no rail), P2 ball in hand", describe(g), g.current == 1 and g.state == rules.PLACING


@check("RULES (end-to-end)", "Real shot: 8-ball sunk in called corner after clearing solids -> win")
def _():
    g = scene({8: (10, 10), 9: (80, 40)}, groups=["solids", "stripes"])
    g.call_pocket(0)
    play(g, 5, aim((30, 30), (10, 10)))
    return "Player 1 wins", describe(g), g.winner == 0


# ============================================================================
# runner
# ============================================================================
def run_all(verbose=True):
    rows, failures = [], 0
    for group, name, fn in REGISTRY:
        try:
            expected, got, ok = fn()
        except Exception as exc:                              # a crash is a failed check
            expected, got, ok = "no exception", "%s: %s" % (type(exc).__name__, exc), False
        failures += (not ok)
        rows.append((group, name, expected, got, ok))
    if verbose:
        width = max(len(r[1]) for r in rows)
        last = None
        for group, name, expected, got, ok in rows:
            if group != last:
                print("\n== %s ==" % group)
                last = group
            print("[%s] %-*s" % ("PASS" if ok else "FAIL", width, name))
            if not ok:
                print("        expected: %s\n        got:      %s" % (expected, got))
        print("\n%d checks, %d passed, %d failed" % (len(rows), len(rows) - failures, failures))
    return rows, failures


def write_markdown(rows, path="verify_results.md"):
    with open(path, "w", encoding="utf-8") as f:
        f.write("| group | check | I expected | code gave | ? |\n|---|---|---|---|---|\n")
        for group, name, expected, got, ok in rows:
            esc = lambda s: str(s).replace("|", "/")
            f.write("| %s | %s | %s | %s | %s |\n" % (group, esc(name), esc(expected), esc(got),
                                                      "PASS" if ok else "FAIL"))
    print("wrote %s" % path)


def test_all_checks():                                        # pytest entry point
    rows, failures = run_all(verbose=False)
    bad = ["%s: expected %s, got %s" % (r[1], r[2], r[3]) for r in rows if not r[4]]
    assert not bad, "\n".join(bad)


if __name__ == "__main__":
    results, n_fail = run_all()
    write_markdown(results)
    sys.exit(1 if n_fail else 0)
