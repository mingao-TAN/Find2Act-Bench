"""One monotonic wall-clock budget, including policy setup and blocked inference."""
import copy
import math
import signal
import time
from contextlib import contextmanager


class WallClockExpired(BaseException):
    """Not an ordinary policy error that an inference retry may swallow."""


class WallClockBudget:
    def __init__(self, seconds):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('Wall-clock budget must be finite and positive')
        self.seconds = float(seconds)
        self.started = None
        self.old_handler = None
        self.deferred = 0

    def start(self):
        if signal.getitimer(signal.ITIMER_REAL)[0]:
            raise RuntimeError('An existing process alarm must not be overwritten')
        self.started = time.monotonic()
        self.old_handler = signal.signal(signal.SIGALRM, self._expired)
        # Repeat if a native simulator callback happens to swallow the exception.
        signal.setitimer(signal.ITIMER_REAL, self.seconds, .25)
        return self.started

    def _expired(self, *unused):
        if self.deferred:
            return  # Finish an in-flight artifact write; never step another action.
        raise WallClockExpired('Whole-episode wall-clock deadline reached')

    @contextmanager
    def finish_artifact_write(self):
        """Do not throw into FFmpeg's generator and permanently close its pipe."""
        self.deferred += 1
        try:
            yield
        finally:
            self.deferred -= 1
        self.check()

    @contextmanager
    def finish_native_step(self):
        """Keep an alarm from unwinding a PhysX callback; wall time still accrues.

        The caller checks the deadline on return, unless the evaluator has
        already terminated the frame. The process watchdog covers a stuck call.
        """
        self.deferred += 1
        try:
            yield
        finally:
            self.deferred -= 1

    def elapsed(self):
        return time.monotonic() - self.started

    def check(self):
        if self.elapsed() >= self.seconds:
            self._expired()

    def cancel(self):
        if self.old_handler is not None:
            signal.setitimer(signal.ITIMER_REAL, 0.)
            signal.signal(signal.SIGALRM, self.old_handler)
            self.old_handler = None


def wall_clock_protocol(protocol, seconds):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Wall-clock budget must be finite and positive')
    result = copy.deepcopy(protocol)
    result['protocol_version'] = '0.3-wall-rc'
    result['timing_mode'] = 'wall_clock'
    result['constraints']['max_sim_seconds'] = None
    result['constraints']['max_wall_seconds'] = float(seconds)
    result['rules']['completion'] = (
        f'Success when the instructed target is fully inside the designated bin at or before {seconds:g} '
        'wall-clock seconds. Native Inside and full geometry containment are both required. '
        'No phase or simulation-time limit. The monotonic timer starts before policy initialization, '
        'after scene loading and initial sensor validation. Model loading, switching, inference, '
        'actions and in-episode logging count; final video flush and process cleanup do not.')
    result['rules']['scene_holdout_claim'] = (
        'Initial fixed subset; some scenes have been used during development. '
        'No strict unseen-scene generalization claim.')
    return result
