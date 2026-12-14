"""Console progress without extra dependencies."""
import sys
from time import monotonic


def duration(seconds):
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Progress:
    def __init__(self, title, total):
        self.title = title
        self.total = total
        self.started = monotonic()
        self.last_print = self.started - 2
        self.terminal = sys.stdout.isatty()
        self.update(0)

    def update(self, current, item=""):
        now = monotonic()
        if current < self.total and now - self.last_print < 1:
            return
        self.last_print = now
        elapsed = now - self.started
        fraction = current / self.total if self.total else 1
        filled = min(20, int(20 * fraction))
        eta = duration(elapsed * (self.total-current) / current) if current else "--:--:--"
        line = (f"{self.title} [{'#' * filled}{'-' * (20-filled)}] "
                f"{current}/{self.total} ({fraction:6.1%}) "
                f"elapsed={duration(elapsed)} ETA={eta} {item[:40]}")
        if self.terminal:
            print("\r" + line.ljust(150), end="\n" if current >= self.total else "", flush=True)
        else:
            print(line, flush=True)
