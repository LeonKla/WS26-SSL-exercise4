"""A small window with the Exercise 4 scoreboard, for runs where the simulator has no overlay.

It looks like the table of the rSoccer evaluation (team names on top, six counters below) but
is standalone: it only needs ``pygame``. pygame is imported when the window is created, so
importing this module without pygame is fine; creating a ``ScoreboardWindow`` then raises
``ImportError``.
"""

WINDOW_SIZE = (1200, 60)
BAR_HEIGHT_PX = 30
BAR_COLOR = (25, 30, 35)
BLUE_TEXT_COLOR = (110, 170, 255)
YELLOW_TEXT_COLOR = (255, 215, 60)
TEXT_COLOR = (255, 255, 255)
REDRAW_SECONDS = 0.1


def scoreboard_labels(stats):
    """The six counters shown in the window, from a mapping of event name to count."""
    return ("Blue Team Goals: {}".format(stats["goal"]),
            "Blue Team Fouls: {}".format(stats["blue_team_fouls"]),
            "Yellow Team Fouls: {}".format(stats["yellow_team_fouls"]),
            "Blue Out of Area: {}".format(stats["blue_out_of_area"]),
            "Yellow Out of Area: {}".format(stats["yellow_out_of_area"]),
            "Ball Interceptions: {}".format(stats["interception"]))


class ScoreboardWindow:
    """Show ``Blue Team (name) - Yellow Team (name)`` and the six counters in their own window."""

    def __init__(self, team_names, title="Exercise 4 scoreboard"):
        import pygame
        self._pygame = pygame
        try:
            pygame.init()
            self._screen = pygame.display.set_mode(WINDOW_SIZE)
        except pygame.error as error:
            raise RuntimeError("cannot open a window: {}".format(error))
        pygame.display.set_caption(title)
        self._team_font = pygame.font.Font(None, 26)
        self._label_font = pygame.font.Font(None, 20)
        self._team_names = team_names
        self._open = True
        self._last_draw = None
        self._last_labels = None

    @property
    def is_open(self):
        return self._open

    def update(self, stats):
        """Redraw if the counters changed or 0.1 s passed; also keeps the window responsive."""
        if not self._open:
            return
        pygame = self._pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return
        labels = scoreboard_labels(stats)
        now = pygame.time.get_ticks() / 1000.0
        if (labels == self._last_labels and self._last_draw is not None
                and now - self._last_draw < REDRAW_SECONDS):
            return
        self._draw(labels)
        self._last_labels = labels
        self._last_draw = now

    def hold(self):
        """Keep the window (and its last numbers) on screen until it is closed."""
        pygame = self._pygame
        while self._open:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    return
            pygame.time.wait(50)

    def close(self):
        if self._open:
            self._open = False
            self._pygame.display.quit()

    def _draw(self, labels):
        pygame = self._pygame
        screen = self._screen
        width = screen.get_width()
        pygame.draw.rect(screen, BAR_COLOR, (0, 0, width, BAR_HEIGHT_PX))
        parts = [
            self._team_font.render("Blue Team ({})".format(self._team_names[0]), True, BLUE_TEXT_COLOR),
            self._team_font.render("  -  ", True, TEXT_COLOR),
            self._team_font.render("Yellow Team ({})".format(self._team_names[1]), True, YELLOW_TEXT_COLOR),
        ]
        x = (width - sum(part.get_width() for part in parts)) // 2
        for part in parts:
            screen.blit(part, (x, (BAR_HEIGHT_PX - part.get_height()) // 2))
            x += part.get_width()
        pygame.draw.rect(screen, BAR_COLOR, (0, BAR_HEIGHT_PX, width, BAR_HEIGHT_PX))
        column_width = width // len(labels)
        for index, label in enumerate(labels):
            text = self._label_font.render(label, True, TEXT_COLOR)
            screen.blit(text, (index * column_width + 8,
                               BAR_HEIGHT_PX + (BAR_HEIGHT_PX - text.get_height()) // 2))
        pygame.display.flip()
