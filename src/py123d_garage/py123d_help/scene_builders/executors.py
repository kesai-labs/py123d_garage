# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""py123d executors with their progress bars forced on, and a process pool that needs no shared-memory semaphores."""

from __future__ import annotations

import multiprocessing
import os
import sys
import traceback
from concurrent.futures import Future
from multiprocessing.connection import Connection, Pipe, wait
from multiprocessing.process import BaseProcess
from typing import Any, cast

from py123d.common.execution import (
    Executor,
    ExecutorResources,
    Task,
    ThreadPoolExecutor,
)
from tqdm import tqdm
from typing_extensions import override


def _serve(connection: Connection, cpus: set[int] | None = None) -> None:
    """
    Runs one worker: answers every (index, fn, args) message with (index, result, traceback).

    Args:
        connection: the worker's end of its pipe.
        cpus: the CPUs to pin the worker to; None keeps the forkserver's set.
    """
    if cpus is not None:
        # Forkserver children inherit the forkserver's CPU set, so the parent's does not reach them.
        os.sched_setaffinity(0, cpus)
    while True:
        try:
            index, fn, args = cast("tuple[int, Any, tuple[Any, ...]]", connection.recv())
        except EOFError:
            return
        try:
            connection.send((index, fn(*args), None))
        except Exception:
            connection.send((index, None, traceback.format_exc()))


def _main_module_names() -> list[str]:
    """
    The main module as the forkserver can import it: by name when started with -m, else nothing.

    Returns:
        the module names to preload
    """
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return [spec.name] if spec is not None else []


class VerboseProcessPoolExecutor(Executor):
    """
    Forkserver workers driven over pipes, with progress bars on.

    Pipes avoid the stdlib pool's /dev/shm semaphores, which a node cleanup can delete and hang the parent.
    """

    def __init__(self, max_workers: int | None = None, cpus: set[int] | None = None) -> None:
        """
        Starts the workers.

        Args:
            max_workers: number of worker processes; the node's logical core count when None.
            cpus: the CPUs the workers run on; None keeps the forkserver's set.
        """
        super().__init__(
            ExecutorResources(
                number_of_nodes=1,
                number_of_gpus_per_node=0,
                number_of_cpus_per_node=max_workers or ExecutorResources.current_node_cpu_count(),
            ),
        )
        context = multiprocessing.get_context("forkserver")
        # Every worker re-runs the main module (torch, Lightning, py123d: ~25 s each, a storm on a network file
        # system); with its imports done once in the forkserver, the workers fork them for free.
        context.set_forkserver_preload(_main_module_names())
        self._workers: list[tuple[BaseProcess, Connection]] = []
        for _ in range(self.number_of_threads):
            parent_connection, child_connection = cast("tuple[Connection[Any, Any], Connection[Any, Any]]", Pipe())
            process = context.Process(target=_serve, args=(child_connection, cpus), daemon=True)
            process.start()
            child_connection.close()
            self._workers.append((process, parent_connection))

    @override
    def _map(
        self,
        task: Task,
        *item_lists: Any,
        verbose: bool = False,
        desc: str | None = None,
    ) -> list[Any]:
        """Inherited, see superclass."""
        del verbose
        name = desc or "ProcessPoolExecutor"
        calls = list(zip(*item_lists, strict=True))
        results: list[Any] = [None] * len(calls)
        idle = [connection for _, connection in self._workers]
        busy: list[Connection] = []
        next_index = 0
        with tqdm(total=len(calls), desc=name, leave=False) as progress:
            while next_index < len(calls) or busy:
                while next_index < len(calls) and idle:
                    connection = idle.pop()
                    connection.send((next_index, task.fn, calls[next_index]))
                    busy.append(connection)
                    next_index += 1
                for ready in cast("list[Connection]", wait(busy)):
                    try:
                        index, result, error = cast("tuple[int, Any, str | None]", ready.recv())
                    except EOFError:
                        self._terminate()
                        raise RuntimeError(f"{name}: a worker process died") from None
                    if error is not None:
                        self._terminate()
                        raise RuntimeError(f"{name} failed in a worker:\n{error}")
                    results[index] = result
                    busy.remove(ready)
                    idle.append(ready)
                    progress.update()
        return results

    @override
    def submit(self, task: Task, *args: Any, **kwargs: Any) -> Future[Any]:
        """Inherited, see superclass."""
        raise NotImplementedError("VerboseProcessPoolExecutor only supports map")

    def _terminate(self) -> None:
        """Closes the pipes and kills every worker."""
        for process, connection in self._workers:
            connection.close()
            process.terminate()
        self._workers = []


class VerboseThreadPoolExecutor(ThreadPoolExecutor):
    """py123d's thread executor with its progress bars on; no py123d caller passes verbose."""

    @override
    def _map(
        self,
        task: Any,
        *item_lists: Any,
        verbose: bool = False,
        desc: str | None = None,
    ) -> list[Any]:
        """Inherited, see superclass."""
        del verbose
        return super()._map(task, *item_lists, verbose=True, desc=desc)
