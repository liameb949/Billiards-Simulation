"""
physics.py - collision physics as PURE FUNCTIONS (no game state, no pygame).

Inputs : positions / velocities of two balls, hit strength, angles.
Outputs: exit velocities, speeds (in/s and mph) and exit angles.

ANGLE CONVENTION: 0 deg = right, 90 deg = up (toward the top rail), counter-clockwise.
"""
import math
from dataclasses import dataclass
from typing import Optional, Tuple

from config import CUSHION_RESTITUTION, DECEL, MAX_HIT_MPH, MPH_TO_IPS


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
