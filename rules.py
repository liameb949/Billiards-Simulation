"""
rules.py - turns, fouls, groups, ball-in-hand and win/loss (American 8-ball, BCA-style).

Inputs : actions from the UI (shoot, place cue ball, call pocket) and the ShotReport
         produced by table.py after the balls stop.
Outputs: whose turn it is, game state, a message for the players, and the winner.
"""
from typing import List, Optional, Tuple

from config import MAX_DT, MAX_TRAVEL
from table import Ball, POCKET_NAMES, ShotReport, Table, group_of_number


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
