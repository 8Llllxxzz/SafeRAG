"""
SafeRAG - Performance Timer Utility

Context manager and decorator for measuring execution time.
"""

import time
from contextlib import ContextDecorator
from dataclasses import dataclass, field


@dataclass
class TimerResult:
    """Holds timing measurement results."""
    elapsed: float = 0.0           # total elapsed seconds
    start_time: float = 0.0
    end_time: float = 0.0
    laps: list[float] = field(default_factory=list)

    @property
    def elapsed_ms(self) -> float:
        return self.elapsed * 1000

    def __repr__(self) -> str:
        if self.elapsed < 1:
            return f"{self.elapsed_ms:.2f} ms"
        return f"{self.elapsed:.4f} s"


class Timer(ContextDecorator):
    """
    Context manager and decorator for timing code blocks.

    Usage as context manager:
        with Timer() as t:
            do_work()
        print(t.result)

    Usage as decorator:
        @Timer()
        def my_func():
            ...

        my_func()
        print(my_func.result)  # accessible on the decorated function
    """

    def __init__(self, name: str = ""):
        self.name = name
        self.result = TimerResult()

    def __enter__(self):
        self.result.start_time = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.result.end_time = time.perf_counter()
        self.result.elapsed = self.result.end_time - self.result.start_time
        return False

    def __call__(self, func):
        """Support @Timer() decorator with .result access on the wrapper."""
        timer_instance = self

        def wrapper(*args, **kwargs):
            timer_instance.result.start_time = time.perf_counter()
            ret = func(*args, **kwargs)
            timer_instance.result.end_time = time.perf_counter()
            timer_instance.result.elapsed = (
                timer_instance.result.end_time - timer_instance.result.start_time
            )
            return ret

        wrapper.result = self.result
        wrapper.timer = self
        return wrapper

    def lap(self) -> float:
        """Record a split time. Returns elapsed since last lap (or start)."""
        now = time.perf_counter()
        last = self.result.laps[-1] if self.result.laps else self.result.start_time
        split = now - last
        self.result.laps.append(now)
        return split

    def __repr__(self) -> str:
        label = f" [{self.name}]" if self.name else ""
        return f"Timer{label}: {self.result}"


def timeit(func):
    """
    Simple @timeit decorator. Prints elapsed time after each call.

    For structured measurement, use @Timer() instead.
    """
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        if elapsed < 1:
            print(f"[timeit] {func.__name__}: {elapsed * 1000:.2f} ms")
        else:
            print(f"[timeit] {func.__name__}: {elapsed:.4f} s")
        return result
    return wrapper
