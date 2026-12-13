"""Generation-tagged connection, lease acquisition, and rollback supervisor.

Single owner of the 5-step connect sequence shared by both blocking ``start()``
and non-blocking background reconnect workers:
``connect -> describe_profile (+ arm_input_factory) -> acquire_body_lease -> list_tools -> start_servo``.
Any partial failure rolls back created input adapters, releases any acquired
body lease, and disconnects the sink cleanly so leases and channels never leak.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
import threading

from stator_teleop.core import AcquireMode, EmbodimentProfile, SessionConfig
from stator_teleop.inputs.base import ArmInputAdapter
from stator_teleop.sink.base import ControlSink


def _trace_scope_cm(trace_id: str) -> AbstractContextManager[str]:
    try:
        from stator.core.tracing import trace_scope
    except ImportError:
        return nullcontext(trace_id)
    return trace_scope(trace_id)


@dataclass(frozen=True, slots=True)
class ConnectResult:
    """Outcome of a single generation-tagged connection attempt."""

    ok: bool
    generation: int
    lease_epoch: int = 0
    tools: tuple[str, ...] = ()
    error: str | None = None
    exception: Exception | None = None
    resolved_profile: EmbodimentProfile | None = None
    created_arm_input: ArmInputAdapter | None = None


class ConnectionSupervisor:
    """Owns connection lifecycle, generation fencing, and partial-failure rollback."""

    def __init__(self, sink: ControlSink) -> None:
        self._sink = sink
        self._worker_lock = threading.Lock()
        self._sink_lifecycle_lock = threading.Lock()
        self._generation: int = 0
        self._connected_generation: int | None = None
        self._in_flight: bool = False
        self._closed: bool = False
        self._connect_thread: threading.Thread | None = None
        self._disconnect_thread: threading.Thread | None = None
        self._pending_result: ConnectResult | None = None

    @property
    def in_flight(self) -> bool:
        with self._worker_lock:
            return self._in_flight

    @property
    def generation(self) -> int:
        with self._worker_lock:
            return self._generation

    def reset_for_start(self) -> None:
        with self._worker_lock:
            self._closed = False

    def acquire_body_lease(
        self,
        *,
        mode: AcquireMode,
        stop_on_takeover: bool,
    ) -> int:
        return self._sink.acquire_lease(
            resource="body",
            mode=mode,
            stop_on_takeover=stop_on_takeover,
        )

    def release_body_lease(self) -> None:
        release_fn = getattr(self._sink, "release_lease", None)
        if not callable(release_fn):
            return
        try:
            release_fn(resource="body")
        except Exception:
            pass

    def list_tools(self) -> tuple[str, ...]:
        list_fn = getattr(self._sink, "list_tools", None)
        if not callable(list_fn):
            return ()
        try:
            tools = list_fn()
        except Exception:
            return ()
        return tuple(str(t) for t in tools)

    def disconnect_sink(self) -> None:
        disconnect_fn = getattr(self._sink, "disconnect", None)
        if callable(disconnect_fn):
            try:
                disconnect_fn()
            except Exception:
                pass
            return
        try:
            self._sink.close()
        except Exception:
            pass

    @staticmethod
    def _close_arm_input(adapter: ArmInputAdapter | None) -> None:
        if adapter is None:
            return
        try:
            adapter.close()
        except Exception:
            pass

    def _rollback(
        self,
        *,
        created_arm_input: ArmInputAdapter | None,
        release_lease: bool,
    ) -> None:
        self._close_arm_input(created_arm_input)
        if release_lease:
            self.release_body_lease()
        self.disconnect_sink()

    def connect_once(
        self,
        *,
        generation: int,
        trace_id: str,
        config: SessionConfig,
        profile: EmbodimentProfile,
        profile_auto: bool,
        has_arm_input: bool,
        has_hand_input: bool,
        arm_input_factory: Callable[[EmbodimentProfile], ArmInputAdapter | None] | None,
        publish_pending: bool = False,
    ) -> ConnectResult | None:
        """Execute the 5-step connect sequence with guaranteed rollback on error/stale generation."""
        with _trace_scope_cm(trace_id):
            with self._sink_lifecycle_lock:
                with self._worker_lock:
                    if self._closed or generation != self._generation:
                        if publish_pending:
                            self._in_flight = False
                        return None

                created_arm_input: ArmInputAdapter | None = None
                lease_acquired = False
                try:
                    self._sink.connect()
                    resolved_profile: EmbodimentProfile | None = None
                    if profile_auto:
                        describe_fn = getattr(self._sink, "describe_profile", None)
                        if not callable(describe_fn):
                            raise RuntimeError(
                                "ControlSink does not support dynamic Describe() (--profile auto)"
                            )
                        resolved_profile = describe_fn()
                        if resolved_profile is None:
                            raise RuntimeError(
                                "Workcell Describe() did not return an EmbodimentProfile"
                            )
                        if not has_arm_input and arm_input_factory is not None:
                            created_arm_input = arm_input_factory(resolved_profile)
                            if created_arm_input is not None:
                                created_arm_input.start()

                    epoch = self.acquire_body_lease(
                        mode=config.acquire_mode,
                        stop_on_takeover=config.stop_on_takeover,
                    )
                    lease_acquired = True
                    tools = self.list_tools()

                    target_profile = (
                        resolved_profile if resolved_profile is not None else profile
                    )
                    effective_has_arm = has_arm_input or created_arm_input is not None
                    active_groups = (
                        *(target_profile.arm_groups() if effective_has_arm else ()),
                        *(target_profile.hand_groups() if has_hand_input else ()),
                    )
                    if active_groups:
                        self._sink.start_servo(active_groups, ttl_s=config.servo_ttl_s)

                    outcome = ConnectResult(
                        ok=True,
                        generation=generation,
                        lease_epoch=epoch,
                        tools=tools,
                        error=None,
                        exception=None,
                        resolved_profile=resolved_profile,
                        created_arm_input=created_arm_input,
                    )
                    with self._worker_lock:
                        stale = self._closed or generation != self._generation
                        if not stale:
                            self._connected_generation = generation
                            if publish_pending:
                                self._pending_result = outcome
                                self._in_flight = False
                    if stale:
                        self._rollback(
                            created_arm_input=created_arm_input,
                            release_lease=lease_acquired,
                        )
                        with self._worker_lock:
                            if self._connected_generation == generation:
                                self._connected_generation = None
                            if publish_pending:
                                self._in_flight = False
                        return None

                    return outcome
                except Exception as exc:
                    self._rollback(
                        created_arm_input=created_arm_input,
                        release_lease=lease_acquired,
                    )
                    failed = ConnectResult(
                        ok=False,
                        generation=generation,
                        error=f"{type(exc).__name__}: {exc}",
                        exception=exc,
                    )
                    with self._worker_lock:
                        if self._connected_generation == generation:
                            self._connected_generation = None
                        if publish_pending:
                            if generation == self._generation and not self._closed:
                                self._pending_result = failed
                            self._in_flight = False
                    return failed

    def connect_blocking(
        self,
        *,
        trace_id: str,
        config: SessionConfig,
        profile: EmbodimentProfile,
        profile_auto: bool,
        has_arm_input: bool,
        has_hand_input: bool,
        arm_input_factory: Callable[[EmbodimentProfile], ArmInputAdapter | None] | None,
    ) -> ConnectResult:
        """Run ``connect_once`` synchronously and re-raise the original exception on failure."""
        with self._worker_lock:
            self._closed = False
            generation = self._generation
        result = self.connect_once(
            generation=generation,
            trace_id=trace_id,
            config=config,
            profile=profile,
            profile_auto=profile_auto,
            has_arm_input=has_arm_input,
            has_hand_input=has_hand_input,
            arm_input_factory=arm_input_factory,
        )
        if result is None:
            raise RuntimeError("Connection cancelled before completion")
        if not result.ok:
            if result.exception is not None:
                raise result.exception
            raise RuntimeError(result.error or "Connection failed")
        return result

    def launch_connect(
        self,
        *,
        trace_id: str,
        config: SessionConfig,
        profile: EmbodimentProfile,
        profile_auto: bool,
        has_arm_input: bool,
        has_hand_input: bool,
        arm_input_factory: Callable[[EmbodimentProfile], ArmInputAdapter | None] | None,
    ) -> bool:
        """Start a background connect worker if none is currently in flight."""
        with self._worker_lock:
            if self._in_flight or self._closed:
                return False
            self._in_flight = True
            self._pending_result = None
            generation = self._generation

        def _worker() -> None:
            try:
                self.connect_once(
                    generation=generation,
                    trace_id=trace_id,
                    config=config,
                    profile=profile,
                    profile_auto=profile_auto,
                    has_arm_input=has_arm_input,
                    has_hand_input=has_hand_input,
                    arm_input_factory=arm_input_factory,
                    publish_pending=True,
                )
            finally:
                with self._worker_lock:
                    if self._in_flight and generation == self._generation:
                        self._in_flight = False

        thread = threading.Thread(
            target=_worker,
            name="teleop-sink-connect",
            daemon=True,
        )
        with self._worker_lock:
            self._connect_thread = thread
        thread.start()
        return True

    def drain_result(self) -> ConnectResult | None:
        """Consume the latest pending connect result if its generation is still current."""
        with self._worker_lock:
            result = self._pending_result
            self._pending_result = None
            current_gen = self._generation
        if result is None:
            return None
        if result.generation != current_gen:
            self._close_arm_input(result.created_arm_input)
            return None
        return result

    def invalidate_and_disconnect_async(self) -> None:
        """Advance generation, discard stale results, and disconnect only the retired client off-tick."""
        with self._worker_lock:
            retired_gen = self._generation
            self._generation += 1
            in_flight = self._in_flight
            pending = self._pending_result
            self._pending_result = None
        if pending is not None:
            self._close_arm_input(pending.created_arm_input)

        # If a connect worker is currently in flight for retired_gen, advancing
        # _generation causes it to roll back its own newly-created connection
        # before releasing _sink_lifecycle_lock.
        if in_flight:
            return

        detach_fn = getattr(self._sink, "detach_connection", None)
        if callable(detach_fn):
            detached_teardown = detach_fn()
            with self._worker_lock:
                if (
                    self._connected_generation is not None
                    and self._connected_generation <= retired_gen
                ):
                    self._connected_generation = None

            def _run_detached() -> None:
                try:
                    detached_teardown()
                except Exception:
                    pass

            thread = threading.Thread(
                target=_run_detached,
                name="teleop-sink-disconnect",
                daemon=True,
            )
            with self._worker_lock:
                self._disconnect_thread = thread
            thread.start()
            return

        def _run_disconnect() -> None:
            with self._sink_lifecycle_lock:
                with self._worker_lock:
                    if (
                        self._connected_generation is not None
                        and self._connected_generation > retired_gen
                    ):
                        return
                self.disconnect_sink()
                with self._worker_lock:
                    if (
                        self._connected_generation is not None
                        and self._connected_generation <= retired_gen
                    ):
                        self._connected_generation = None

        thread = threading.Thread(
            target=_run_disconnect,
            name="teleop-sink-disconnect",
            daemon=True,
        )
        with self._worker_lock:
            self._disconnect_thread = thread
        thread.start()

    def close(self, *, join_timeout_s: float = 0.5) -> None:
        """Cancel pending connects, close discarded adapters, and join worker threads."""
        with self._worker_lock:
            self._closed = True
            self._generation += 1
            pending = self._pending_result
            self._pending_result = None
            connect_thread = self._connect_thread
            disconnect_thread = self._disconnect_thread

        if pending is not None:
            self._close_arm_input(pending.created_arm_input)

        for worker in (connect_thread, disconnect_thread):
            if worker is not None and worker.is_alive():
                worker.join(timeout=join_timeout_s)
