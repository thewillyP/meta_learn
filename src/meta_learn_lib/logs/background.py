import contextlib
from collections.abc import Callable, Generator
from concurrent.futures import Future, ThreadPoolExecutor

from .lib_types import Logging, Picture, Scalars
from .logs import LogTo, opened


@contextlib.contextmanager
def logging_to(kinds: tuple[LogTo, ...], run_id: str, title: str, settings: str) -> Generator[Logging]:
    with contextlib.ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as worker:
        sinks = [stack.enter_context(opened(kind, run_id, title, settings)) for kind in kinds]
        waiting: list[Future[None]] = []

        def in_background(write: Callable[[Logging], None]) -> None:
            while waiting and waiting[0].done():
                waiting.pop(0).result()
            waiting.extend(worker.submit(write, sink) for sink in sinks)

        def wait() -> None:
            while waiting:
                waiting.pop(0).result()

        def scalars(table: Scalars) -> None:
            if len(table.iterations) > 0:
                in_background(lambda sink: sink.scalars(table))

        def picture(image: Picture) -> None:
            in_background(lambda sink: sink.picture(image))

        def flush() -> None:
            in_background(lambda sink: sink.flush())
            wait()

        yield Logging(scalars=scalars, picture=picture, flush=flush)
        wait()
