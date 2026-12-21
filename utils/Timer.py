import time


class TimerError(Exception):
    """Raised when the Timer is used incorrectly."""


class Timer:
    def __init__(self):
        self._start_time = None
        self._elapsed_time = None

    def start(self):
        if self._start_time is not None:
            raise TimerError("Timer is already running")
        self._start_time = time.perf_counter()

    def end(self):
        if self._start_time is None:
            raise TimerError("Timer has not been started")
        self._elapsed_time = time.perf_counter() - self._start_time
        self._start_time = None
        return self._elapsed_time

    def elapsed(self):
        if self._elapsed_time is None:
            raise TimerError("Timer has not finished yet; call start() then end()")
        return self._elapsed_time

    def show_elapsed_time(self):
        return f"{self.elapsed():.4f}s"

    def __str__(self):
        if self._elapsed_time is None:
            return "Timer(not finished)"
        return self.show_elapsed_time()

    # Context manager support: `with Timer() as t: ...`
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.end()
        return False  # don't swallow exceptions