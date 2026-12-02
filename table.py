"""
table.py - the persistent state (Ball list inside Table) and the physics engine.

Inputs : a shot (strength, angle) and time steps dt from the caller.
Outputs: updated ball positions/velocities, plus a ShotReport (first contact,
         balls pocketed, rail hits) that rules.py uses to judge the shot.
Table coordinates: origin = top-left of the playing surface, +x right, +y DOWN, inches.
"""
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from config import (BALL_DIAMETER, BALL_RADIUS, CORNER_POCKET_DIAMETER, DECEL, DIAM2,
                    PLACEMENT_EPS, RANDOM_LAYOUT_GAP, SIDE_POCKET_DIAMETER, STOP_SPEED,
                    TABLE_LENGTH, TABLE_WIDTH)
from physics import (CollisionResult, angle_to_vector, predict_collision, reflect_off_cushion,
                     speed_after_distance, strength_to_speed)


def group_of_number(n: int) -> Optional[str]:
    if 1 <= n <= 7:
        return "solids"
    if 9 <= n <= 15:
        return "stripes"
    return None                               # cue ball (0) or 8-ball


@dataclass
class Ball:
    number: int                                # 0 = cue, 1-7 solids, 8, 9-15 stripes
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    pocketed: bool = False
    in_hand: bool = False                      # cue ball waiting to be placed by hand
    pocket_index: Optional[int] = None

    @property
    def on_table(self) -> bool:
        return not self.pocketed and not self.in_hand

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    @property
    def moving(self) -> bool:
        return self.vx != 0.0 or self.vy != 0.0


@dataclass
class ShotReport:
    """Everything the rules need to know about the shot in progress."""
    first_contact: Optional[int] = None        # number of first ball the cue ball hit
    pocketed: List[int] = field(default_factory=list)          # 0 = cue ball
    pocket_of: Dict[int, int] = field(default_factory=dict)    # ball number -> pocket index
    rail_after_contact: bool = False


@dataclass
class PathPrediction:
    end: Tuple[float, float]                   # where the aim line stops (rail or ghost ball)
    target: Optional[Ball]
    contact: Optional[Tuple[float, float]]     # cue ball center at first contact
    collision: Optional[CollisionResult]


POCKET_NAMES = ["top-left", "top-middle", "top-right",
                "bottom-left", "bottom-middle", "bottom-right"]


class Table:
    """
    Owns the list of balls (the persistent data structure) and advances the physics.
    Balls live in `self.balls`; index 0 is always the cue ball.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        L, W = TABLE_LENGTH, TABLE_WIDTH
        rc, rs = CORNER_POCKET_DIAMETER / 2, SIDE_POCKET_DIAMETER / 2
        # (x, y, capture radius).  Corner pocket centers sit on the table corners.
        self.pockets: List[Tuple[float, float, float]] = [
            (0, 0, rc), (L / 2, 0, rs), (L, 0, rc),
            (0, W, rc), (L / 2, W, rs), (L, W, rc),
        ]
        self.balls: List[Ball] = []
        self.last_collision: Optional[Tuple[int, int, CollisionResult]] = None
        self.randomize_layout()

    # ---------- setup ---------------------------------------------------------
    @property
    def cue(self) -> Ball:
        return self.balls[0]

    def randomize_layout(self) -> None:
        """16 balls at random spots: none touching, none near a rail/pocket, none pocketed."""
        self.balls = []
        for n in range(16):
            for _ in range(20000):
                x = self.rng.uniform(BALL_RADIUS, TABLE_LENGTH - BALL_RADIUS)
                y = self.rng.uniform(BALL_RADIUS, TABLE_WIDTH - BALL_RADIUS)
                if self.placement_error(x, y, RANDOM_LAYOUT_GAP) is None:
                    self.balls.append(Ball(n, x, y))
                    break
            else:
                raise RuntimeError("Could not find a legal spot for ball %d" % n)

    def placement_error(self, x: float, y: float, gap: float = PLACEMENT_EPS) -> Optional[str]:
        """None if a ball center may legally sit at (x, y); otherwise the reason it can't."""
        r = BALL_RADIUS
        if x < r or x > TABLE_LENGTH - r or y < r or y > TABLE_WIDTH - r:
            return "too close to a rail (must be at least one ball radius away)"
        for px, py, pr in self.pockets:
            if math.hypot(x - px, y - py) < pr + r:
                return "too close to a pocket"
        for b in self.balls:
            if b.on_table and math.hypot(x - b.x, y - b.y) < BALL_DIAMETER + gap:
                return "overlaps another ball"
        return None

    # ---------- queries -------------------------------------------------------
    def any_moving(self) -> bool:
        return any(b.moving for b in self.balls if b.on_table)

    def max_speed(self) -> float:
        return max((b.speed for b in self.balls if b.on_table), default=0.0)

    # ---------- shooting ------------------------------------------------------
    def hit_cue_ball(self, strength: float, angle_deg: float) -> None:
        ux, uy = angle_to_vector(angle_deg)
        speed = strength_to_speed(strength)
        self.cue.vx, self.cue.vy = ux * speed, uy * speed

    def predict_cue_path(self, angle_deg: float, strength: float) -> PathPrediction:
        """
        Ray-cast the cue ball along `angle_deg` (ignoring rails/spin) to find the first ball
        it hits, then use predict_collision() to forecast both balls' exit angles and speeds.
        """
        cue = self.cue
        ux, uy = angle_to_vector(angle_deg)
        best_t, target = math.inf, None
        for b in self.balls:
            if b.number == 0 or not b.on_table:
                continue
            fx, fy = b.x - cue.x, b.y - cue.y
            proj = fx * ux + fy * uy
            if proj <= 0:
                continue
            perp2 = fx * fx + fy * fy - proj * proj
            if perp2 >= DIAM2:
                continue
            t = proj - math.sqrt(DIAM2 - perp2)
            if t < best_t:
                best_t, target = t, b
        t_rail = math.inf
        r = BALL_RADIUS
        if ux > 1e-12:
            t_rail = min(t_rail, (TABLE_LENGTH - r - cue.x) / ux)
        elif ux < -1e-12:
            t_rail = min(t_rail, (r - cue.x) / ux)
        if uy > 1e-12:
            t_rail = min(t_rail, (TABLE_WIDTH - r - cue.y) / uy)
        elif uy < -1e-12:
            t_rail = min(t_rail, (r - cue.y) / uy)

        t_end = min(best_t, t_rail)
        end = (cue.x + ux * t_end, cue.y + uy * t_end)
        if target is None or best_t >= t_rail:
            return PathPrediction(end, None, None, None)
        v0 = strength_to_speed(strength)
        vc = speed_after_distance(v0, best_t)
        if vc <= 0:
            return PathPrediction(end, target, end, None)
        result = predict_collision(end, (ux * vc, uy * vc), (target.x, target.y), (0.0, 0.0))
        return PathPrediction(end, target, end, result)

    # ---------- engine --------------------------------------------------------
    def step(self, dt: float, report: ShotReport) -> None:
        """Advance every ball by `dt` seconds: friction + motion, collisions, pockets, rails."""
        live = [b for b in self.balls if b.on_table]

        # 1) rolling resistance (constant deceleration opposing motion) and movement
        for b in live:
            if b.moving:
                sp = math.hypot(b.vx, b.vy)
                sp_new = sp - DECEL * dt
                if sp_new <= STOP_SPEED:
                    b.vx = b.vy = 0.0
                else:
                    k = sp_new / sp
                    b.vx *= k
                    b.vy *= k
                    b.x += b.vx * dt
                    b.y += b.vy * dt

        # 2) ball-ball collisions
        n = len(live)
        for i in range(n):
            a = live[i]
            for j in range(i + 1, n):
                b = live[j]
                if not (a.moving or b.moving):
                    continue
                dx = b.x - a.x
                if dx > BALL_DIAMETER or dx < -BALL_DIAMETER:
                    continue
                dy = b.y - a.y
                if dy > BALL_DIAMETER or dy < -BALL_DIAMETER:
                    continue
                if dx * dx + dy * dy < DIAM2:
                    self._collide(a, b, report, dt)

        # 3) pockets (checked before rails so balls can drop in near the corners)
        for b in live:
            if not b.moving:
                continue
            for idx, (px, py, pr) in enumerate(self.pockets):
                if (b.x - px) ** 2 + (b.y - py) ** 2 <= pr * pr:
                    b.pocketed = True
                    b.pocket_index = idx
                    b.vx = b.vy = 0.0
                    report.pocketed.append(b.number)
                    report.pocket_of[b.number] = idx
                    break

        # 4) cushions
        r = BALL_RADIUS
        for b in live:
            if b.pocketed:
                continue
            hit = False
            if b.x < r:
                b.x = r
                if b.vx < 0:
                    b.vx = reflect_off_cushion(b.vx)
                hit = True
            elif b.x > TABLE_LENGTH - r:
                b.x = TABLE_LENGTH - r
                if b.vx > 0:
                    b.vx = reflect_off_cushion(b.vx)
                hit = True
            if b.y < r:
                b.y = r
                if b.vy < 0:
                    b.vy = reflect_off_cushion(b.vy)
                hit = True
            elif b.y > TABLE_WIDTH - r:
                b.y = TABLE_WIDTH - r
                if b.vy > 0:
                    b.vy = reflect_off_cushion(b.vy)
                hit = True
            if hit and report.first_contact is not None:
                report.rail_after_contact = True

    @staticmethod
    def _time_of_impact(a: Ball, b: Ball, dt: float) -> float:
        """
        How long ago (seconds, 0..dt) the two balls first touched, found by running their
        relative motion BACKWARD from the overlapped positions we detected at the end of the step:
            |r - u*tau| = D   with r = b - a (center offset), u = vb - va (relative velocity)
        -> (u.u) tau^2 - 2 (r.u) tau + (r.r - D^2) = 0.   Returns 0 if they aren't closing.
        """
        rx, ry = b.x - a.x, b.y - a.y
        ux, uy = b.vx - a.vx, b.vy - a.vy
        uu = ux * ux + uy * uy
        ru = rx * ux + ry * uy
        if uu < 1e-12 or ru >= 0:
            return 0.0
        disc = ru * ru - uu * (rx * rx + ry * ry - DIAM2)
        if disc < 0:
            return 0.0
        tau = (ru + math.sqrt(disc)) / uu
        return min(max(tau, 0.0), dt)

    def _collide(self, a: Ball, b: Ball, report: ShotReport, dt: float) -> None:
        """
        Resolve one ball-ball impact.  Because we only notice it after the balls overlap, we
        (1) rewind both balls to the exact instant of contact, so the line of centers - and
        therefore the exit angles - are the true ones, not ones skewed by how deep we overlapped,
        (2) apply predict_collision() there, then (3) roll both forward for the rest of the step.
        This makes the result nearly independent of the time step (see test_physics.py).
        """
        tau = self._time_of_impact(a, b, dt)
        ax, ay = a.x - a.vx * tau, a.y - a.vy * tau
        bx, by = b.x - b.vx * tau, b.y - b.vy * tau
        dx, dy = bx - ax, by - ay
        dist = math.hypot(dx, dy) or 1e-9
        nx, ny = dx / dist, dy / dist
        if tau == 0.0:                       # fallback: just push the overlap apart along the normal
            push = (BALL_DIAMETER - dist) / 2
            ax, ay, bx, by = ax - nx * push, ay - ny * push, bx + nx * push, by + ny * push
        closing = (a.vx - b.vx) * nx + (a.vy - b.vy) * ny
        if closing <= 0:
            a.x, a.y, b.x, b.y = ax, ay, bx, by
            return
        res = predict_collision((ax, ay), (a.vx, a.vy), (bx, by), (b.vx, b.vy))
        a.vx, a.vy = res.v1
        b.vx, b.vy = res.v2
        a.x, a.y = ax + a.vx * tau, ay + a.vy * tau
        b.x, b.y = bx + b.vx * tau, by + b.vy * tau
        if closing > 1.0:
            self.last_collision = (a.number, b.number, res)
        if report.first_contact is None and (a.number == 0 or b.number == 0):
            report.first_contact = b.number if a.number == 0 else a.number
