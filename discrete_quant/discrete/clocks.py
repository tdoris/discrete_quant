"""Event clocks on integer price-state paths.

A clock turns a stream of observations (time, k) into events. Three
deterministic threshold operators, all with an integer threshold h > 0:

    displacement   Anchor a. When |k - a| >= h, emit ONE event carrying the
                   full observed move and set a = k. Nothing is interpolated:
                   a 5h jump is one event.
    virtual        Anchor a. When |k - a| >= h, emit floor(|k - a| / h) events
                   of size h and move a by that many steps, carrying the
                   residual. A different statistic from the above.
    directional    Track the running extreme of the current trend. When the
                   path retraces h or more from it, confirm a reversal: the
                   event is timestamped at the CONFIRMING observation, never
                   back-dated to the extreme, so a live feature cannot see it
                   early. The new trend's extreme starts at that observation.

Times are integers and must be non-decreasing; repeated timestamps are
processed in the order given. Gaps are just larger elapsed times. ``reset``
re-anchors without emitting, for session boundaries, halts and ladder changes,
and whatever displacement was open is recorded as censored.

For two instruments, an instrument's own event index cannot be aligned with
another's. ``JointDisplacementClock`` advances when either leg crosses its
threshold and reports both legs' moves over the same interval.
"""

from typing import NamedTuple

from .strict import require_int

DISPLACEMENT = "displacement"
VIRTUAL = "virtual"
DIRECTIONAL = "directional"


class ClockSpec(NamedTuple):
    kind: str
    threshold: int


class Event(NamedTuple):
    time: int        # time of the observation that produced the event
    index: int       # position of that observation in the stream
    sign: int        # +1 up, -1 down
    size: int        # signed displacement credited to this event
    elapsed: int     # time since the previous event or anchor


class DirectionalEvent(NamedTuple):
    time: int            # confirmation time: when the reversal became knowable
    index: int
    sign: int            # direction of the NEW trend
    extreme: int         # the extreme of the trend that just ended
    extreme_time: int    # when that extreme was observed (strictly informational)
    extreme_index: int
    value: int           # the confirming observation
    excess: int          # how far past the threshold the confirming move landed
    overshoot: int       # how far the ended trend ran beyond its own confirmation
    elapsed: int         # time since the previous confirmation (or the start)


def _threshold(h):
    require_int(h, "threshold")
    if h <= 0:
        raise ValueError("threshold must be a positive integer")
    return h


class _Clock:
    def __init__(self, threshold):
        self.threshold = _threshold(threshold)
        self.observations = 0     # eligible observations seen
        self.events = 0
        self.resets = 0
        self.censored = []        # open displacement discarded at each reset
        self._time = None
        self._index = -1

    def _observe(self, time, k):
        require_int(time, "time")
        require_int(k, "coordinate")
        if self._time is not None and time < self._time:
            raise ValueError("times must be non-decreasing")
        self._time = time
        self._index += 1
        self.observations += 1

    def reset(self):
        """Re-anchor at the next observation without emitting anything."""
        self.resets += 1
        self.censored.append(self.open_displacement)
        self._clear()


class DisplacementClock(_Clock):
    kind = DISPLACEMENT

    def __init__(self, threshold):
        super().__init__(threshold)
        self._clear()

    def _clear(self):
        self._anchor = self._anchor_time = self._last = None

    @property
    def open_displacement(self):
        """Signed move since the anchor that has not yet produced an event."""
        return 0 if self._anchor is None else self._last - self._anchor

    def update(self, time, k):
        self._observe(time, k)
        if self._anchor is None:
            self._anchor, self._anchor_time, self._last = k, time, k
            return []
        self._last = k
        d = k - self._anchor
        if abs(d) < self.threshold:
            return []
        event = Event(time, self._index, 1 if d > 0 else -1, d, time - self._anchor_time)
        self._anchor, self._anchor_time = k, time
        self.events += 1
        return [event]


class VirtualCrossingClock(DisplacementClock):
    kind = VIRTUAL

    def update(self, time, k):
        self._observe(time, k)
        if self._anchor is None:
            self._anchor, self._anchor_time, self._last = k, time, k
            return []
        self._last = k
        d = k - self._anchor
        steps = abs(d) // self.threshold
        if steps == 0:
            return []
        sign = 1 if d > 0 else -1
        # all crossings were first observable now; only the first carries the wait
        out = [Event(time, self._index, sign, sign * self.threshold,
                     time - self._anchor_time if i == 0 else 0) for i in range(steps)]
        self._anchor += sign * steps * self.threshold
        self._anchor_time = time
        self.events += steps
        return out


class DirectionalChangeClock(_Clock):
    kind = DIRECTIONAL

    def __init__(self, threshold):
        super().__init__(threshold)
        self._clear()

    def _clear(self):
        self.direction = 0           # 0 until the first confirmation
        self._hi = self._lo = None   # (value, time, index) of the running extremes
        self._confirm_value = None
        self._confirm_time = None
        self._last = None

    @property
    def open_displacement(self):
        """Signed retracement from the current trend's extreme (0 if none)."""
        if self._last is None or self.direction == 0:
            return 0
        extreme = self._hi if self.direction > 0 else self._lo
        return self._last - extreme[0]

    def update(self, time, k):
        self._observe(time, k)
        here = (k, time, self._index)
        if self._last is None:
            self._hi = self._lo = here
            self._confirm_time = time
            self._last = k
            return []
        self._last = k
        h = self.threshold
        if self.direction >= 0 and self._hi[0] - k >= h:
            new, extreme = -1, self._hi        # retraced down from the high
        elif self.direction <= 0 and k - self._lo[0] >= h:
            new, extreme = 1, self._lo         # retraced up from the low
        else:
            # ties keep the earliest time an extreme was reached
            if k > self._hi[0]:
                self._hi = here
            if k < self._lo[0]:
                self._lo = here
            return []
        overshoot = 0 if self._confirm_value is None else abs(extreme[0] - self._confirm_value)
        event = DirectionalEvent(time, self._index, new, extreme[0], extreme[1], extreme[2], k,
                                 abs(k - extreme[0]) - h, overshoot, time - self._confirm_time)
        self.direction = new
        self._hi = self._lo = here             # the new trend starts at the confirmation
        self._confirm_value, self._confirm_time = k, time
        self.events += 1
        return [event]


_CLOCKS = {DISPLACEMENT: DisplacementClock, VIRTUAL: VirtualCrossingClock,
           DIRECTIONAL: DirectionalChangeClock}


def make_clock(spec):
    kind, threshold = spec
    if kind not in _CLOCKS:
        raise ValueError(f"unknown clock kind {kind!r}")
    return _CLOCKS[kind](threshold)


def event_stream(path, clock_spec):
    """Events of one clock over a path.

    ``path`` yields (time, k) or (time, k, session). A change of session value
    resets the clock before that observation is processed, so no event spans a
    session boundary.
    """
    clock = make_clock(clock_spec)
    session, started = None, False
    for obs in path:
        if len(obs) == 3:
            time, k, this = obs
            if started and this != session:
                clock.reset()
            session = this
        else:
            time, k = obs
        started = True
        yield from clock.update(time, k)


def event_spectrum(path, thresholds, kind=DISPLACEMENT):
    """Event counts at each threshold over the same observations: the
    multiscale spectrum (N_h for h in thresholds). For a driftless diffusion
    counts fall roughly as h^-2; that is a benchmark, not a law."""
    path = list(path)
    return {h: sum(1 for _ in event_stream(path, ClockSpec(kind, h))) for h in thresholds}


class JointEvent(NamedTuple):
    time: int
    index: int
    dx: int           # both legs' signed moves over the same interval
    dy: int
    x_triggered: bool
    y_triggered: bool
    elapsed: int


class JointDisplacementClock:
    """One clock for a pair: an event whenever EITHER leg has moved at least
    its own threshold since the last joint event. Both anchors then move, so
    every event reports the two legs over an identical interval."""

    def __init__(self, threshold_x, threshold_y):
        self.threshold_x = _threshold(threshold_x)
        self.threshold_y = _threshold(threshold_y)
        self.observations = self.events = self.resets = 0
        self.censored = []
        self._index = -1
        self._time = None
        self._anchor = None

    @property
    def open_displacement(self):
        if self._anchor is None:
            return (0, 0)
        return (self._last[0] - self._anchor[0], self._last[1] - self._anchor[1])

    def reset(self):
        self.resets += 1
        self.censored.append(self.open_displacement)
        self._anchor = None

    def update(self, time, kx, ky):
        require_int(time, "time")
        require_int(kx, "coordinate")
        require_int(ky, "coordinate")
        if self._time is not None and time < self._time:
            raise ValueError("times must be non-decreasing")
        self._time = time
        self._index += 1
        self.observations += 1
        self._last = (kx, ky)
        if self._anchor is None:
            self._anchor = (kx, ky, time)
            return []
        dx, dy = kx - self._anchor[0], ky - self._anchor[1]
        hit_x, hit_y = abs(dx) >= self.threshold_x, abs(dy) >= self.threshold_y
        if not (hit_x or hit_y):
            return []
        event = JointEvent(time, self._index, dx, dy, hit_x, hit_y, time - self._anchor[2])
        self._anchor = (kx, ky, time)
        self.events += 1
        return [event]
