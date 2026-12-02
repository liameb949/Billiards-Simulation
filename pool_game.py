"""
pool_game.py - START HERE.  Run:  python pool_game.py      (needs:  pip install pygame)

pygame front end: draws the table, reads strength/angle/clicks, and calls into
rules.Game (which owns table.Table, which uses physics.py).  No physics lives here.

Controls: type strength (0-10) and angle (0-360; 0 = right, 90 = up), Enter to shoot.
          Click the table to aim at a point; click to place the cue ball after a foul;
          click a pocket to call the 8-ball; hold SPACE to fast-forward; Esc quits.
"""
import math
import sys
from typing import Tuple

import pygame

from config import BALL_RADIUS, MAX_HIT_MPH, TABLE_LENGTH, TABLE_WIDTH
from physics import angle_to_vector, vector_to_angle
from rules import AIMING, GAME_OVER, PLACING, SIMULATING, Game
from table import Ball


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
