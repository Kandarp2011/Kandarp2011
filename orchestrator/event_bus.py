"""Event Bus - Async publish/subscribe event system for the framework.

Agents and orchestration components publish events, and any interested
subscriber can react to them (e.g. logging, progress updates, webhooks).
"""

import asyncio
import logging
from enum import Enum
from typing import Any, Callable, Coroutine, Dict, List, Union

logger = logging.getLogger(__name__)


class EventType(str, Enum):
    """All event types that can flow through the event bus."""

    TASK_STARTED = "task_started"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"
    PLAN_CREATED = "plan_created"
    PROJECT_COMPLETE = "project_complete"
    FILE_CREATED = "file_created"
    AGENT_LOG = "agent_log"
    RETRY = "retry"


# Handler type: sync or async callable that accepts the event data dict
Handler = Union[
    Callable[[Dict[str, Any]], None],
    Callable[[Dict[str, Any]], Coroutine[Any, Any, None]],
]


class Event:
    """Represents a single event flowing through the bus.

    Attributes:
        event_type: The EventType enum value.
        data: Arbitrary payload dict.
    """

    def __init__(self, event_type: EventType, data: Dict[str, Any]):
        self.event_type = event_type
        self.data = data

    def __repr__(self) -> str:
        return f"Event(type={self.event_type}, data_keys={list(self.data.keys())})"


class EventBus:
    """Simple async event bus with publish/subscribe semantics.

    Supports both synchronous and asynchronous handler functions.
    Errors in handlers are caught and logged so they never crash the pipeline.

    Example usage::

        bus = EventBus()

        @bus.on(EventType.TASK_COMPLETED)
        async def handle_completion(data):
            print(f"Task done: {data['task_id']}")

        await bus.publish(EventType.TASK_COMPLETED, {"task_id": "T001"})
    """

    def __init__(self):
        """Initialize an empty event bus."""
        self._handlers: Dict[EventType, List[Handler]] = {et: [] for et in EventType}
        self._history: List[Event] = []
        self._max_history = 500

    def subscribe(self, event_type: EventType, handler: Handler) -> None:
        """Register a handler for a specific event type.

        Args:
            event_type: The EventType to listen for.
            handler: Callable (sync or async) that receives the event data dict.
        """
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)
        logger.debug(f"EventBus: subscribed handler to {event_type}")

    def on(self, event_type: EventType) -> Callable:
        """Decorator syntax for subscribing handlers.

        Args:
            event_type: The EventType to listen for.

        Returns:
            Decorator function.

        Example::
            @bus.on(EventType.TASK_STARTED)
            async def my_handler(data): ...
        """
        def decorator(fn: Handler) -> Handler:
            self.subscribe(event_type, fn)
            return fn
        return decorator

    async def publish(self, event_type: EventType, data: Dict[str, Any]) -> None:
        """Publish an event to all registered handlers.

        Handlers are called concurrently using asyncio.gather.
        Any handler that raises an exception has its error logged and ignored.

        Args:
            event_type: The EventType to publish.
            data: Payload dict passed to all handlers.
        """
        event = Event(event_type, data)

        # Keep rolling history
        self._history.append(event)
        if len(self._history) > self._max_history:
            self._history.pop(0)

        logger.debug(f"EventBus: publishing {event}")

        handlers = self._handlers.get(event_type, [])
        if not handlers:
            return

        tasks = []
        for handler in handlers:
            try:
                result = handler(data)
                if asyncio.iscoroutine(result):
                    tasks.append(result)
            except Exception as e:
                logger.error(f"EventBus: sync handler error for {event_type}: {e}")

        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for r in results:
                if isinstance(r, Exception):
                    logger.error(f"EventBus: async handler error for {event_type}: {r}")

    def unsubscribe(self, event_type: EventType, handler: Handler) -> bool:
        """Remove a handler from an event type.

        Args:
            event_type: The EventType to remove handler from.
            handler: The exact handler callable to remove.

        Returns:
            True if the handler was found and removed, False otherwise.
        """
        if event_type in self._handlers:
            try:
                self._handlers[event_type].remove(handler)
                return True
            except ValueError:
                pass
        return False

    def get_history(self, event_type: EventType = None) -> List[Event]:
        """Retrieve event history, optionally filtered by type.

        Args:
            event_type: Optional filter; if None, all events are returned.

        Returns:
            List of Event objects.
        """
        if event_type is None:
            return list(self._history)
        return [e for e in self._history if e.event_type == event_type]

    def clear_history(self) -> None:
        """Clear all stored event history."""
        self._history.clear()

    def handler_count(self, event_type: EventType) -> int:
        """Return the number of registered handlers for an event type.

        Args:
            event_type: The EventType to check.

        Returns:
            Number of registered handlers.
        """
        return len(self._handlers.get(event_type, []))
