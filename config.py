"""
config.py - every physical constant and tuning knob in one place.

Units: inches and seconds.  Change a number here and the whole project follows.
(Display/pixel settings live in pool_game.py because only the UI uses them.)
"""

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
FRICTION_COEFF = 0.015          # rolling resistance, balls assumed to roll without slipping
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
