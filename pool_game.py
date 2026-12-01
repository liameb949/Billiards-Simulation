"""
pool_game.py  -  Two-player 8-ball pool (American / BCA-style rules) in pygame
===========================================================================

Run:   pip install pygame
       python pool_game.py

UNITS & CONVENTIONS
-------------------
* Physics runs in inches and seconds.  Display scale: SCALE pixels per inch.
* Table coordinates: origin = top-left corner of the playing surface,
  +x to the right, +y DOWN (same as the screen).
* ANGLES are absolute, in degrees, measured the way you'd draw them on paper:
      0   = right      90  = toward the top rail
      180 = left       270 = toward the bottom rail     (counter-clockwise)
  `angle_to_vector` / `vector_to_angle` convert between that and (vx, vy).
* Hit strength 0-10  ->  0-30 mph  (1 mph = 17.6 in/s).

FILE LAYOUT
-----------
1. Constants
2. Collision physics (pure functions - the part you asked for)
3. Ball / Table  (persistent state + the time-stepping engine)
4. Game          (turns, fouls, groups, ball-in-hand, win/loss)
5. pygame front end
"""

import math
import random
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pygame

# =============================================================================
# 1. CONSTANTS
# =============================================================================
# --- Table (regulation 9-ft table playing surface, 2:1) ----------------------
TABLE_LENGTH = 100.0            # in  (x direction)
TABLE_WIDTH = 50.0              # in  (y direction)
BALL_DIAMETER = 2.25            # in  (standard pool ball)
BALL_RADIUS = BALL_DIAMETER / 2
DIAM2 = BALL_DIAMETER ** 2
CORNER_POCKET_DIAMETER = 4.5    # in  (standard corner pocket mouth)
SIDE_POCKET_DIAMETER = 5.0      # in  (standard side pocket mouth)

# --- Motion -------------------------------------------------------------------
GRAVITY = 386.09                # in/s^2
FRICTION_COEFF = 0.080          # rolling resistance, balls assumed to roll without slipping
DECEL = FRICTION_COEFF * GRAVITY            # constant deceleration, ~5.79 in/s^2
MPH_TO_IPS = 17.6               # 1 mph = 17.6 in/s
MAX_HIT_MPH = 30.0              # strength 10
CUSHION_RESTITUTION = 0.85      # rails are NOT perfectly elastic; ball-ball collisions are.
                                # Set to 1.0 if you want lossless rails too.
STOP_SPEED = 0.25               # in/s: below this a ball is considered stopped

# --- Integration --------------------------------------------------------------
MAX_DT = 1 / 240                # largest physics step (s)
MAX_TRAVEL = 0.5                # a ball never moves more than this per step (in) -> no tunnelling
RANDOM_LAYOUT_GAP = 0.5         # min clearance between balls at the start (in)
PLACEMENT_EPS = 0.01            # clearance required when placing a ball by hand (in)

# --- Display ------------------------------------------------------------------
SCALE = 11                      # pixels per inch
ORIGIN_X, ORIGIN_Y = 80, 110    # top-left of playing surface on screen
RAIL_PX = 30
WIN_W, WIN_H = 1260, 830
FPS = 60
FAST_FORWARD = 8.0              # hold SPACE while balls roll

BALL_COLORS = {
    1: (240, 200, 0), 2: (0, 70, 200), 3: (220, 30, 30), 4: (100, 30, 140),
    5: (240, 120, 0), 6: (0, 130, 60), 7: (130, 20, 30), 8: (15, 15, 15),
}


# =============================================================================
# 2. COLLISION PHYSICS  (pure functions, no game state)
# =============================================================================
def mph_to_ips(mph: float) -> float:
    return mph * MPH_TO_IPS


def ips_to_mph(ips: float) -> float:
    return ips / MPH_TO_IPS


def strength_to_speed(strength: float) -> float:
    """Hit strength 0-10 -> launch speed in inches/second (0-30 mph)."""
    return mph_to_ips(MAX_HIT_MPH * strength / 10.0)


def angle_to_vector(angle_deg: float) -> Tuple[float, float]:
    """Absolute angle (0=right, 90=up, CCW) -> unit vector in table/screen coords."""
    a = math.radians(angle_deg)
    return math.cos(a), -math.sin(a)          # minus: screen y points down


def vector_to_angle(vx: float, vy: float) -> float:
    """(vx, vy) in table/screen coords -> absolute angle in [0, 360)."""
    return math.degrees(math.atan2(-vy, vx)) % 360.0


@dataclass
class CollisionResult:
    """Outcome of a ball-ball collision.  Angles are None for a ball left at rest."""
    v1: Tuple[float, float]
    v2: Tuple[float, float]

    @property
    def speed1(self) -> float:
        return math.hypot(*self.v1)

    @property
    def speed2(self) -> float:
        return math.hypot(*self.v2)

    @property
    def angle1(self) -> Optional[float]:
        return vector_to_angle(*self.v1) if self.speed1 > 1e-6 else None

    @property
    def angle2(self) -> Optional[float]:
        return vector_to_angle(*self.v2) if self.speed2 > 1e-6 else None

    @property
    def mph1(self) -> float:
        return ips_to_mph(self.speed1)

    @property
    def mph2(self) -> float:
        return ips_to_mph(self.speed2)


def contact_normal(p1, p2) -> Tuple[float, float]:
    """Unit vector pointing from ball 1's center to ball 2's center (line of impact)."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    d = math.hypot(dx, dy)
    if d < 1e-12:
        raise ValueError("Ball centers coincide; collision normal undefined.")
    return dx / d, dy / d


def predict_collision(p1, v1, p2, v2, m1: float = 1.0, m2: float = 1.0) -> CollisionResult:
    """
    Perfectly elastic collision of two smooth balls at the moment of contact.

    p1, p2 : centers (x, y);  v1, v2 : velocities (vx, vy);  m1, m2 : masses (default equal).

    Physics:  the impulse acts ONLY along the line of centers (frictionless contact),
      * tangential velocity components (perpendicular to the line of centers) are unchanged
      * normal components follow the 1-D elastic formulas
            v1n' = ((m1-m2) v1n + 2 m2 v2n) / (m1+m2)
            v2n' = ((m2-m1) v2n + 2 m1 v1n) / (m1+m2)
        For equal masses this simply swaps the normal components, which is why a cue
        ball hitting a stationary ball off-center leaves at exactly 90 deg to it.
    If the balls aren't closing on each other, velocities are returned unchanged.
    """
    nx, ny = contact_normal(p1, p2)
    v1n = v1[0] * nx + v1[1] * ny
    v2n = v2[0] * nx + v2[1] * ny
    if v1n - v2n <= 0:                         # separating or parallel: no collision
        return CollisionResult(tuple(v1), tuple(v2))
    v1n_after = ((m1 - m2) * v1n + 2 * m2 * v2n) / (m1 + m2)
    v2n_after = ((m2 - m1) * v2n + 2 * m1 * v1n) / (m1 + m2)
    new1 = (v1[0] + (v1n_after - v1n) * nx, v1[1] + (v1n_after - v1n) * ny)
    new2 = (v2[0] + (v2n_after - v2n) * nx, v2[1] + (v2n_after - v2n) * ny)
    return CollisionResult(new1, new2)


def speed_after_distance(v0: float, distance: float) -> float:
    """Speed left after rolling `distance` inches with constant rolling-resistance deceleration."""
    v_sq = v0 * v0 - 2 * DECEL * distance
    return math.sqrt(v_sq) if v_sq > 0 else 0.0


def reflect_off_cushion(v: float, restitution: float = CUSHION_RESTITUTION) -> float:
    """Velocity component perpendicular to a rail after bouncing."""
    return -v * restitution


# =============================================================================
# 3. BALL / TABLE  (persistent state + engine)
# =============================================================================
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
                    self._collide(a, b, report)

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

    def _collide(self, a: Ball, b: Ball, report: ShotReport) -> None:
        dx, dy = b.x - a.x, b.y - a.y
        dist = math.hypot(dx, dy) or 1e-9
        nx, ny = dx / dist, dy / dist
        # push the overlapping balls apart along the line of centers
        push = (BALL_DIAMETER - dist) / 2
        a.x -= nx * push
        a.y -= ny * push
        b.x += nx * push
        b.y += ny * push
        closing = (a.vx - b.vx) * nx + (a.vy - b.vy) * ny
        if closing <= 0:
            return
        res = predict_collision((a.x, a.y), (a.vx, a.vy), (b.x, b.y), (b.vx, b.vy))
        a.vx, a.vy = res.v1
        b.vx, b.vy = res.v2
        if closing > 1.0:
            self.last_collision = (a.number, b.number, res)
        if report.first_contact is None and (a.number == 0 or b.number == 0):
            report.first_contact = b.number if a.number == 0 else a.number


# =============================================================================
# 4. GAME / RULES  (American 8-ball, BCA-style, simplified)
# =============================================================================
AIMING, PLACING, SIMULATING, GAME_OVER = "aiming", "placing", "simulating", "over"


class Game:
    """
    Rules implemented
    -----------------
    * Table starts OPEN (no break).  The first legally pocketed ball assigns solids/stripes.
    * You keep shooting while you legally pocket one of your own balls; otherwise turn passes.
    * FOULS -> opponent gets BALL IN HAND anywhere on the table:
        - cue ball pocketed (scratch)
        - cue ball hits no ball
        - first ball hit is not yours (or is the 8 before you're on it; or the 8 on an open table)
        - after the cue ball hits an object ball, no ball is pocketed and no ball touches a rail
    * Pocketed object balls stay down (no re-spotting); you may pocket opponent balls (not a foul).
    * Fouls don't assign groups.
    * 8-ball: you must call its pocket (click the pocket) once your group is cleared.
      You LOSE if you pocket it early, in the wrong pocket, or on a foul/scratch;
      you WIN by pocketing it in the called pocket on a clean shot.
    """

    def __init__(self, seed: Optional[int] = None):
        self.table = Table(seed)
        self.groups: List[Optional[str]] = [None, None]
        self.current = 0
        self.state = AIMING
        self.called_pocket: Optional[int] = None
        self.report = ShotReport()
        self.shot_on_eight = False
        self.winner: Optional[int] = None
        self.cue_old_pos: Optional[Tuple[float, float]] = None
        self.message = "Player 1: table is open. Enter strength and angle, then shoot."
        self.message_kind = "info"             # info | good | foul

    # ---------- helpers -------------------------------------------------------
    @property
    def cue(self) -> Ball:
        return self.table.cue

    def remaining(self, group: str) -> List[Ball]:
        return [b for b in self.table.balls if not b.pocketed and group_of_number(b.number) == group]

    def needs_call(self) -> bool:
        g = self.groups[self.current]
        return g is not None and not self.remaining(g)

    def player_name(self, p: int) -> str:
        return "Player %d" % (p + 1)

    def _say(self, text: str, kind: str = "info") -> None:
        self.message, self.message_kind = text, kind

    # ---------- player actions ------------------------------------------------
    def call_pocket(self, idx: int) -> None:
        if self.state == AIMING and self.needs_call():
            self.called_pocket = idx
            self._say("8-ball called in the %s pocket." % POCKET_NAMES[idx])

    def place_cue(self, x: float, y: float) -> bool:
        err = self.table.placement_error(x, y)
        if err:
            self._say("Can't place the cue ball there: %s." % err, "foul")
            return False
        c = self.cue
        c.x, c.y, c.vx, c.vy = x, y, 0.0, 0.0
        c.in_hand = False
        c.pocketed = False
        self.cue_old_pos = None
        self.state = AIMING
        self._say("%s: cue ball placed. Take your shot." % self.player_name(self.current))
        return True

    def shoot(self, strength: float, angle: float) -> bool:
        if self.state != AIMING:
            return False
        if strength <= 0:
            self._say("Strength is 0 - the cue ball wouldn't move. Pick 0-10 (above 0).", "foul")
            return False
        if self.needs_call() and self.called_pocket is None:
            self._say("You're on the 8-ball: click a pocket to call it first.", "foul")
            return False
        self.shot_on_eight = self.needs_call()
        self.report = ShotReport()
        self.table.last_collision = None
        self.table.hit_cue_ball(strength, angle)
        self.state = SIMULATING
        self._say("Balls rolling...  (hold SPACE to fast-forward)")
        return True

    # ---------- simulation loop ----------------------------------------------
    def update(self, dt: float, speed_mult: float = 1.0) -> None:
        if self.state != SIMULATING:
            return
        remaining = dt * speed_mult
        substeps = 0
        while remaining > 1e-9 and substeps < 800:
            vmax = self.table.max_speed()
            step = MAX_DT if vmax <= 0 else min(MAX_DT, MAX_TRAVEL / vmax)
            step = min(step, remaining)
            self.table.step(step, self.report)
            remaining -= step
            substeps += 1
            if not self.table.any_moving():
                self.end_shot()
                return

    # ---------- end-of-shot rules ---------------------------------------------
    def end_shot(self) -> None:
        p = self.current
        opp = 1 - p
        rep = self.report
        pocketed_obj = [n for n in rep.pocketed if n != 0]
        scratch = 0 in rep.pocketed
        fouls: List[str] = []

        if scratch:
            fouls.append("cue ball pocketed (scratch)")
        if rep.first_contact is None:
            fouls.append("cue ball didn't hit any ball")
        else:
            fc = rep.first_contact
            if self.shot_on_eight:
                if fc != 8:
                    fouls.append("first ball hit wasn't the 8-ball")
            elif self.groups[p] is None:
                if fc == 8:
                    fouls.append("hit the 8-ball first on an open table")
            elif group_of_number(fc) != self.groups[p]:
                fouls.append("first ball hit wasn't one of your %s" % self.groups[p])
            if not pocketed_obj and not rep.rail_after_contact:
                fouls.append("no ball was pocketed and none reached a rail")

        # ---- 8-ball decides the game ---------------------------------------
        if 8 in pocketed_obj:
            right_pocket = rep.pocket_of[8] == self.called_pocket
            if self.shot_on_eight and not fouls and right_pocket:
                self._finish(p, "pocketed the 8-ball in the called pocket")
            elif not self.shot_on_eight:
                self._finish(opp, "%s pocketed the 8-ball too early" % self.player_name(p))
            elif fouls:
                self._finish(opp, "%s pocketed the 8-ball but fouled (%s)" % (self.player_name(p), fouls[0]))
            else:
                self._finish(opp, "%s pocketed the 8-ball in the wrong pocket" % self.player_name(p))
            return

        self.called_pocket = None

        # ---- foul: ball in hand for the opponent ---------------------------
        if fouls:
            cue = self.cue
            if not scratch:
                self.cue_old_pos = (cue.x, cue.y)
            cue.pocketed = False
            cue.in_hand = True
            cue.vx = cue.vy = 0.0
            self.current = opp
            self.state = PLACING
            self._say("FOUL by %s: %s.  %s has ball in hand - click anywhere legal to place the cue ball."
                      % (self.player_name(p), "; ".join(fouls), self.player_name(opp)), "foul")
            return

        # ---- legal shot -----------------------------------------------------
        if pocketed_obj and self.groups[p] is None:
            types = {group_of_number(n) for n in pocketed_obj}
            chosen = types.pop() if len(types) == 1 else group_of_number(rep.first_contact)
            self.groups[p] = chosen
            self.groups[opp] = "stripes" if chosen == "solids" else "solids"
            self._say("%s is %s, %s is %s.  %s shoots again."
                      % (self.player_name(p), chosen, self.player_name(opp), self.groups[opp],
                         self.player_name(p)), "good")
            self.state = AIMING
            return

        own = [n for n in pocketed_obj if group_of_number(n) == self.groups[p]]
        if own:
            self.state = AIMING
            self._say("%s pocketed %s - shoots again." % (self.player_name(p), ", ".join(map(str, own))), "good")
        else:
            self.current = opp
            self.state = AIMING
            extra = ""
            if pocketed_obj:
                extra = " (opponent's ball %s went down.)" % ", ".join(map(str, pocketed_obj))
            self._say("No legal pocket.%s %s's turn." % (extra, self.player_name(opp)))
        if self.needs_call():
            self._say(self.message + "  Call the 8-ball pocket (click a pocket).")

    def _finish(self, winner: int, why: str) -> None:
        self.winner = winner
        self.state = GAME_OVER
        self._say("%s wins - %s." % (self.player_name(winner), why), "good")


# =============================================================================
# 5. PYGAME FRONT END
# =============================================================================
def to_screen(x: float, y: float) -> Tuple[float, float]:
    return ORIGIN_X + x * SCALE, ORIGIN_Y + y * SCALE


def to_table(px: float, py: float) -> Tuple[float, float]:
    return (px - ORIGIN_X) / SCALE, (py - ORIGIN_Y) / SCALE


def ball_color(n: int) -> Tuple[int, int, int]:
    if n == 0:
        return (245, 245, 240)
    return BALL_COLORS[n if n <= 8 else n - 8]


def make_ball_sprite(number: int, font: "pygame.font.Font") -> "pygame.Surface":
    """Supersampled ball sprite: solid or striped, with number disc."""
    ss, size = 4, 25
    big = pygame.Surface((size * ss, size * ss), pygame.SRCALPHA)
    c = size * ss // 2
    rad = int(BALL_RADIUS * SCALE * ss)
    base = ball_color(number)
    if number > 8:
        pygame.draw.circle(big, (245, 245, 240), (c, c), rad)
        band = pygame.Rect(0, c - int(rad * 0.55), size * ss, int(rad * 1.1))
        big.set_clip(band)
        pygame.draw.circle(big, base, (c, c), rad)
        big.set_clip(None)
    else:
        pygame.draw.circle(big, base, (c, c), rad)
    pygame.draw.circle(big, (40, 40, 40), (c, c), rad, ss)
    if number > 0:
        pygame.draw.circle(big, (250, 250, 250), (c, c), int(rad * 0.5))
    sprite = pygame.transform.smoothscale(big, (size, size))
    if number > 0:
        txt = font.render(str(number), True, (10, 10, 10))
        sprite.blit(txt, txt.get_rect(center=(size // 2, size // 2)))
    return sprite


def dashed_line(surf, color, p1, p2, dash=8, gap=6, width=1) -> None:
    x1, y1 = p1
    x2, y2 = p2
    length = math.hypot(x2 - x1, y2 - y1)
    if length < 1:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    d = 0.0
    while d < length:
        e = min(d + dash, length)
        pygame.draw.line(surf, color, (x1 + ux * d, y1 + uy * d), (x1 + ux * e, y1 + uy * e), width)
        d += dash + gap


class InputBox:
    def __init__(self, rect, text):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.active = False


def fmt_num(v: float) -> str:
    return "%g" % round(v, 2)


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("8-Ball Pool - 2 Players")
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        self.clock = pygame.time.Clock()
        names = "arial,helvetica,dejavusans,liberationsans"
        self.f_small = pygame.font.SysFont(names, 15)
        self.f_med = pygame.font.SysFont(names, 19)
        self.f_big = pygame.font.SysFont(names, 28, bold=True)
        self.f_ball = pygame.font.SysFont(names, 11, bold=True)
        self.sprites = [make_ball_sprite(n, self.f_ball) for n in range(16)]
        self.icons = {n: pygame.transform.smoothscale(self.sprites[n], (18, 18)) for n in range(16)}
        self.game = Game()
        y = WIN_H - 128
        self.box_strength = InputBox((190, y, 70, 30), "5")
        self.box_angle = InputBox((420, y, 80, 30), "0")
        self.box_strength.active = True
        self.shoot_rect = pygame.Rect(540, y - 2, 130, 34)

    # ---------- input ---------------------------------------------------------
    def parse_inputs(self):
        try:
            s = float(self.box_strength.text)
            a = float(self.box_angle.text)
        except ValueError:
            return None, "Enter numbers for strength (0-10) and angle (0-360)."
        if not 0 <= s <= 10:
            return None, "Strength must be between 0 and 10."
        if not 0 <= a <= 360:
            return None, "Angle must be between 0 and 360."
        return (s, a % 360.0), None

    def try_shoot(self):
        vals, err = self.parse_inputs()
        if err:
            self.game._say(err, "foul")
            return
        self.game.shoot(*vals)

    def nudge(self, box, delta, lo, hi, wrap=False):
        try:
            v = float(box.text)
        except ValueError:
            v = lo
        v += delta
        v = v % 360.0 if wrap else max(lo, min(hi, v))
        box.text = fmt_num(v)

    def handle_key(self, ev):
        g = self.game
        if ev.key == pygame.K_ESCAPE:
            pygame.quit()
            sys.exit()
        if g.state == GAME_OVER:
            if ev.key == pygame.K_r:
                self.game = Game()
            return
        if g.state != AIMING:
            return
        shift = 5 if ev.mod & pygame.KMOD_SHIFT else 1
        if ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.try_shoot()
        elif ev.key == pygame.K_TAB:
            self.box_strength.active, self.box_angle.active = self.box_angle.active, self.box_strength.active
        elif ev.key == pygame.K_UP:
            self.nudge(self.box_strength, 0.5 * shift, 0, 10)
        elif ev.key == pygame.K_DOWN:
            self.nudge(self.box_strength, -0.5 * shift, 0, 10)
        elif ev.key == pygame.K_LEFT:
            self.nudge(self.box_angle, 1 * shift, 0, 360, wrap=True)
        elif ev.key == pygame.K_RIGHT:
            self.nudge(self.box_angle, -1 * shift, 0, 360, wrap=True)
        else:
            box = self.box_strength if self.box_strength.active else self.box_angle if self.box_angle.active else None
            if box is None:
                return
            if ev.key == pygame.K_BACKSPACE:
                box.text = box.text[:-1]
            elif ev.unicode and ev.unicode in "0123456789." and len(box.text) < 6:
                box.text += ev.unicode

    def handle_click(self, pos):
        g = self.game
        if g.state == GAME_OVER or g.state == SIMULATING:
            return
        tx, ty = to_table(*pos)
        on_table = 0 <= tx <= TABLE_LENGTH and 0 <= ty <= TABLE_WIDTH
        if g.state == PLACING:
            if on_table:
                g.place_cue(tx, ty)
            return
        # AIMING
        if self.shoot_rect.collidepoint(pos):
            self.try_shoot()
            return
        for box, other in ((self.box_strength, self.box_angle), (self.box_angle, self.box_strength)):
            if box.rect.collidepoint(pos):
                box.active, other.active = True, False
                return
        if g.needs_call():
            for idx, (px, py, pr) in enumerate(g.table.pockets):
                sx, sy = to_screen(px, py)
                if math.hypot(pos[0] - sx, pos[1] - sy) <= pr * SCALE + 6:
                    g.call_pocket(idx)
                    return
        if on_table:
            c = g.cue
            if math.hypot(tx - c.x, ty - c.y) > 0.5:
                self.box_angle.text = fmt_num(vector_to_angle(tx - c.x, ty - c.y))

    # ---------- drawing -------------------------------------------------------
    def text(self, s, font, color, pos, anchor="topleft"):
        surf = font.render(s, True, color)
        rect = surf.get_rect(**{anchor: pos})
        self.screen.blit(surf, rect)
        return rect

    def draw_table(self):
        scr = self.screen
        tw, th = TABLE_LENGTH * SCALE, TABLE_WIDTH * SCALE
        wood = pygame.Rect(ORIGIN_X - RAIL_PX, ORIGIN_Y - RAIL_PX, tw + 2 * RAIL_PX, th + 2 * RAIL_PX)
        pygame.draw.rect(scr, (92, 56, 28), wood, border_radius=16)
        pygame.draw.rect(scr, (60, 36, 18), wood, 3, border_radius=16)
        pygame.draw.rect(scr, (18, 105, 62), (ORIGIN_X, ORIGIN_Y, tw, th))
        pygame.draw.rect(scr, (12, 75, 44), (ORIGIN_X, ORIGIN_Y, tw, th), 3)
        for i in range(1, 8):                       # diamonds
            if i == 4:
                continue
            x = ORIGIN_X + tw * i / 8
            for y in (ORIGIN_Y - RAIL_PX // 2, ORIGIN_Y + th + RAIL_PX // 2):
                pygame.draw.circle(scr, (225, 215, 180), (int(x), y), 3)
        for i in range(1, 4):
            y = ORIGIN_Y + th * i / 4
            for x in (ORIGIN_X - RAIL_PX // 2, ORIGIN_X + tw + RAIL_PX // 2):
                pygame.draw.circle(scr, (225, 215, 180), (x, int(y)), 3)
        g = self.game
        for idx, (px, py, pr) in enumerate(self.game.table.pockets):
            sx, sy = to_screen(px, py)
            pygame.draw.circle(scr, (8, 8, 8), (int(sx), int(sy)), int(pr * SCALE))
            if g.called_pocket == idx:
                pygame.draw.circle(scr, (255, 230, 60), (int(sx), int(sy)), int(pr * SCALE) + 3, 3)
            elif g.state == AIMING and g.needs_call():
                pygame.draw.circle(scr, (255, 255, 255), (int(sx), int(sy)), int(pr * SCALE) + 3, 1)

    def draw_ball(self, ball: Ball):
        sx, sy = to_screen(ball.x, ball.y)
        self.screen.blit(self.sprites[ball.number], (round(sx - 12.5), round(sy - 12.5)))

    def draw_balls(self):
        for b in self.game.table.balls:
            if b.on_table:
                self.draw_ball(b)

    def draw_aiming(self):
        g = self.game
        vals, err = self.parse_inputs()
        if err:
            return
        strength, angle = vals
        cue = g.cue
        cx, cy = to_screen(cue.x, cue.y)
        ux, uy = angle_to_vector(angle)
        pred = g.table.predict_cue_path(angle, strength)
        ex, ey = to_screen(*pred.end)
        dashed_line(self.screen, (255, 255, 255), (cx, cy), (ex, ey))
        if pred.target is not None and pred.contact is not None:
            pygame.draw.circle(self.screen, (255, 255, 255), (int(ex), int(ey)), int(BALL_RADIUS * SCALE), 1)
            res = pred.collision
            if res is not None:
                if res.angle2 is not None:
                    dx, dy = angle_to_vector(res.angle2)
                    tx, ty = to_screen(pred.target.x, pred.target.y)
                    pygame.draw.line(self.screen, (255, 235, 90), (tx, ty), (tx + dx * 70, ty + dy * 70), 2)
                if res.angle1 is not None:
                    dx, dy = angle_to_vector(res.angle1)
                    pygame.draw.line(self.screen, (160, 220, 255), (ex, ey), (ex + dx * 55, ey + dy * 55), 2)
        # cue stick, pulled back with strength
        pull = 10 + strength * 4
        sx0, sy0 = cx - ux * (12.4 + pull), cy - uy * (12.4 + pull)
        sx1, sy1 = cx - ux * (12.4 + pull + 260), cy - uy * (12.4 + pull + 260)
        pygame.draw.line(self.screen, (215, 180, 120), (sx0, sy0), (sx1, sy1), 6)
        pygame.draw.line(self.screen, (50, 30, 15), (sx1 + ux * 90, sy1 + uy * 90), (sx1, sy1), 8)
        pygame.draw.line(self.screen, (120, 190, 230), (sx0, sy0), (sx0 + ux * 5, sy0 + uy * 5), 6)

    def draw_placing(self):
        g = self.game
        scr = self.screen
        r = BALL_RADIUS
        x0, y0 = to_screen(r, r)
        x1, y1 = to_screen(TABLE_LENGTH - r, TABLE_WIDTH - r)
        pygame.draw.rect(scr, (255, 255, 255), (x0, y0, x1 - x0, y1 - y0), 1)
        for px, py, pr in g.table.pockets:
            sx, sy = to_screen(px, py)
            pygame.draw.circle(scr, (255, 90, 90), (int(sx), int(sy)), int((pr + r) * SCALE), 1)
        if g.cue_old_pos:
            ox, oy = to_screen(*g.cue_old_pos)
            pygame.draw.circle(scr, (200, 200, 200), (int(ox), int(oy)), int(r * SCALE), 1)
        mx, my = pygame.mouse.get_pos()
        tx, ty = to_table(mx, my)
        if 0 <= tx <= TABLE_LENGTH and 0 <= ty <= TABLE_WIDTH:
            ok = g.table.placement_error(tx, ty) is None
            ghost = self.sprites[0].copy()
            ghost.set_alpha(190)
            scr.blit(ghost, (mx - 12.5, my - 12.5))
            pygame.draw.circle(scr, (90, 255, 120) if ok else (255, 70, 70), (mx, my), int(r * SCALE) + 2, 2)

    def draw_top_bar(self):
        g = self.game
        scr = self.screen
        for p in (0, 1):
            left = p == 0
            x = 30 if left else WIN_W - 30
            anchor = "topleft" if left else "topright"
            grp = g.groups[p]
            label = "%s  -  %s" % (g.player_name(p), grp.upper() if grp else "OPEN TABLE")
            active = g.current == p and g.state != GAME_OVER
            color = (255, 230, 90) if active else (210, 210, 210)
            self.text(label, self.f_med, color, (x, 12), anchor)
            if grp:
                nums = range(1, 8) if grp == "solids" else range(9, 16)
                remaining = {b.number for b in g.remaining(grp)}
                for i, n in enumerate(nums):
                    icon = self.icons[n].copy()
                    if n not in remaining:
                        icon.set_alpha(60)
                    px = x + i * 22 if left else x - (6 - i) * 22 - 18
                    scr.blit(icon, (px, 42))
        turn = "GAME OVER" if g.state == GAME_OVER else "%s's turn" % g.player_name(g.current)
        self.text(turn, self.f_big, (255, 255, 255), (WIN_W // 2, 10), "midtop")
        sub = {AIMING: "aim & shoot", PLACING: "ball in hand", SIMULATING: "balls moving", GAME_OVER: ""}[g.state]
        self.text(sub, self.f_small, (190, 190, 190), (WIN_W // 2, 46), "midtop")

    def draw_bottom(self):
        g = self.game
        scr = self.screen
        y = WIN_H - 128
        enabled = g.state == AIMING
        col = (240, 240, 240) if enabled else (120, 120, 120)
        self.text("Strength (0-10):", self.f_med, col, (30, y + 4))
        self.text("Angle (0-360):", self.f_med, col, (300, y + 4))
        for box in (self.box_strength, self.box_angle):
            pygame.draw.rect(scr, (245, 245, 245) if enabled else (90, 90, 90), box.rect, border_radius=4)
            border = (255, 200, 0) if (box.active and enabled) else (40, 40, 40)
            pygame.draw.rect(scr, border, box.rect, 3, border_radius=4)
            self.text(box.text + ("|" if box.active and enabled else ""), self.f_med, (10, 10, 10),
                      (box.rect.x + 8, box.rect.y + 4))
        pygame.draw.rect(scr, (200, 50, 50) if enabled else (90, 60, 60), self.shoot_rect, border_radius=6)
        self.text("SHOOT (Enter)", self.f_med, (255, 255, 255), self.shoot_rect.center, "center")
        vals, err = self.parse_inputs()
        if vals and enabled:
            mph = vals[0] * MAX_HIT_MPH / 10
            self.text("= %.1f mph" % mph, self.f_small, (200, 200, 200), (690, y + 8))
        # message
        kind_color = {"info": (235, 235, 235), "good": (120, 255, 150), "foul": (255, 130, 110)}[g.message_kind]
        self.text(g.message, self.f_med, kind_color, (30, y + 44))
        # prediction / last collision
        line = ""
        if g.state == AIMING and vals:
            pred = g.table.predict_cue_path(vals[1], vals[0])
            if pred.collision is not None and pred.target is not None:
                r = pred.collision
                a1 = "stops" if r.angle1 is None else "%.0f deg @ %.1f mph" % (r.angle1, r.mph1)
                a2 = "stops" if r.angle2 is None else "%.0f deg @ %.1f mph" % (r.angle2, r.mph2)
                line = "Predicted first hit (ball %d): cue ball leaves -> %s | ball %d leaves -> %s" % (
                    pred.target.number, a1, pred.target.number, a2)
        elif g.table.last_collision:
            a, b, r = g.table.last_collision
            a1 = "stopped" if r.angle1 is None else "%.0f deg @ %.1f mph" % (r.angle1, r.mph1)
            a2 = "stopped" if r.angle2 is None else "%.0f deg @ %.1f mph" % (r.angle2, r.mph2)
            line = "Last collision: ball %d -> %s | ball %d -> %s" % (a, a1, b, a2)
        self.text(line, self.f_small, (255, 235, 150), (30, y + 74))
        hint = ("Click table = aim at that point  |  Tab = switch field  |  Up/Down = strength  |  "
                "Left/Right = angle (Shift = x5)  |  0 deg = right, 90 = up  |  hold SPACE = fast-forward")
        self.text(hint, self.f_small, (150, 150, 150), (30, y + 98))

    def draw_game_over(self):
        g = self.game
        overlay = pygame.Surface((WIN_W, 150), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 190))
        self.screen.blit(overlay, (0, WIN_H // 2 - 100))
        self.text(g.message, self.f_big, (255, 235, 120), (WIN_W // 2, WIN_H // 2 - 70), "midtop")
        self.text("Press R for a new game  |  Esc to quit", self.f_med, (230, 230, 230),
                  (WIN_W // 2, WIN_H // 2 - 20), "midtop")

    def draw(self):
        self.screen.fill((28, 30, 36))
        self.draw_top_bar()
        self.draw_table()
        self.draw_balls()
        g = self.game
        if g.state == AIMING:
            self.draw_aiming()
        elif g.state == PLACING:
            self.draw_placing()
        self.draw_bottom()
        if g.state == GAME_OVER:
            self.draw_game_over()
        pygame.display.flip()

    # ---------- main loop -----------------------------------------------------
    def run(self):
        while True:
            dt = min(self.clock.tick(FPS) / 1000.0, 1 / 20)
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                elif ev.type == pygame.KEYDOWN:
                    self.handle_key(ev)
                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    self.handle_click(ev.pos)
            fast = pygame.key.get_pressed()[pygame.K_SPACE]
            self.game.update(dt, FAST_FORWARD if fast else 1.0)
            self.draw()


if __name__ == "__main__":
    App().run()
