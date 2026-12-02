"""Model calls in OpenAI's background mode, continued by a retried model activity attempt.

With ``background=True`` in ``ModelSettings.extra_args`` or ``extra_body``, OpenAI runs the
response as a job and answers with its ID before the response finishes. The Agents SDK
takes that first answer for the model's reply. The model activity instead records the ID
in its heartbeat details and polls the response until it finishes, so that a retried
attempt polls the same response instead of paying for a new one.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any, cast

from openai import AsyncOpenAI, NotFoundError
from openai.resources.responses import AsyncResponses
from openai.types.responses import Response

from temporalio import activity
from temporalio.api.enums.v1 import PendingActivityState
from temporalio.client import WorkflowExecutionStatus
from temporalio.exceptions import ApplicationError

# The heartbeat details key that carries the response ID to the next attempt. An
# attempt on a newer Worker reads what an older one wrote, so keep it stable.
_RESPONSE_ID_KEY = "background_response_id"

_RUNNING = frozenset({"queued", "in_progress"})

# The codes of a failed response that a retry, which sends the same request, may not
# meet again. Any other code means OpenAI found fault with the request itself.
_RETRYABLE_FAILURES = frozenset(
    {"server_error", "rate_limit_exceeded", "vector_store_timeout"}
)

# Workflow statuses after which no attempt of the activity runs again.
_CLOSED = frozenset(
    {
        WorkflowExecutionStatus.COMPLETED,
        WorkflowExecutionStatus.FAILED,
        WorkflowExecutionStatus.CANCELED,
        WorkflowExecutionStatus.TERMINATED,
        WorkflowExecutionStatus.CONTINUED_AS_NEW,
        WorkflowExecutionStatus.TIMED_OUT,
    }
)

# Seconds between reads of a running response: the first wait, then doubling up to
# the longest.
_FIRST_POLL = 1.0
_LONGEST_POLL = 5.0
# Seconds that a read may take. A stalled read would otherwise hide behind the
# heartbeats for as long as the client's own timeout of 10 minutes.
_READ_TIMEOUT = 30.0
# Seconds that cancelling a response, or describing the workflow, may hold up the end
# of the attempt.
_CANCEL_TIMEOUT = 5.0
_DESCRIBE_TIMEOUT = 5.0

# Request options that reads and cancels repeat from the create, such as the headers a
# gateway authenticates.
_REQUEST_OPTIONS = ("extra_headers", "extra_query")


def requests_background(extra_args: Mapping[str, Any] | None, extra_body: Any) -> bool:
    """Whether model settings ask for OpenAI's background mode."""
    if extra_args and extra_args.get("background") is True:
        return True
    return (
        isinstance(extra_body, Mapping)
        and cast(Mapping[str, Any], extra_body).get("background") is True
    )


class BackgroundResponse:
    """The background response of one model activity attempt.

    ``client`` is the OpenAI client to give the Agents SDK. Its ``responses.create``
    continues the response that an earlier attempt recorded, or starts one, and returns
    it once it has finished. Every other request goes to the wrapped client unchanged.
    """

    def __init__(self, client: AsyncOpenAI) -> None:
        """Wrap ``client`` for one attempt."""
        self._responses = client.responses
        # _Client delegates to the client instead of subclassing AsyncOpenAI, hence
        # the cast.
        self.client = cast(
            AsyncOpenAI,
            cast(object, _Client(client, _Responses(self._responses, self))),
        )
        self.response_id = _earlier_response_id()
        # Whether the response may still be running, so that cancelling it helps.
        self.running = self.response_id is not None
        self._options: dict[str, Any] = {}
        self._read_options: dict[str, Any] = {}

    def heartbeat_details(self) -> tuple[Any, ...]:
        """The heartbeat details that name the response for a later attempt."""
        if self.response_id is None:
            return ()
        return ({_RESPONSE_ID_KEY: self.response_id},)

    async def create(self, kwargs: dict[str, Any]) -> Response:
        """Continue the earlier attempt's response, or start one, and wait for it."""
        self._options = {key: kwargs[key] for key in _REQUEST_OPTIONS if key in kwargs}
        self._read_options = {**self._options, "timeout": _READ_TIMEOUT}
        if kwargs.get("include"):
            # A read returns fields such as encrypted reasoning only if it asks too.
            self._read_options["include"] = kwargs["include"]
        response = await self._continue()
        if response is None:
            response = await self._start(kwargs)
        return await self._wait(response)

    async def stop_waiting(self, error: BaseException) -> None:
        """Cancel the response after ``error`` unless a retry will continue it."""
        if self.running and not await self._continued_later(error):
            await self.cancel()

    async def cancel(self) -> None:
        """Cancel the response if it may still be running. Logs a failure."""
        response_id = self.response_id
        if response_id is None or not self.running:
            return
        self.running = False
        try:
            await asyncio.wait_for(
                self._responses.cancel(
                    response_id, **self._options, timeout=_CANCEL_TIMEOUT
                ),
                _CANCEL_TIMEOUT,
            )
        except Exception:
            activity.logger.warning(
                "Could not cancel background response %s; it may run to the end and "
                "be billed",
                response_id,
                exc_info=True,
            )
        else:
            activity.logger.debug("Cancelled background response %s", response_id)

    async def _continued_later(self, error: BaseException) -> bool:
        """Whether a later attempt will continue the response after ``error``."""
        info = activity.info()
        if info.is_local:
            # A local activity records no heartbeat details for its retry to read.
            return False
        if isinstance(error, ApplicationError) and error.non_retryable:
            return False
        details = activity.cancellation_details()
        if details is not None:
            if details.cancel_requested:
                return False
            if details.not_found:
                # Core reports a closed workflow and an attempt that the server timed
                # out alike, so ask the server whether the activity is still pending.
                return await self._still_pending() is not False
            if details.paused or details.reset:
                # The activity runs again once unpaused, or from its first attempt
                # after a reset, and reads the details.
                return True
        # A failure, or a Worker shutdown, which fails the attempt: the server retries
        # it unless the retry policy it sent allows no more attempts.
        policy = info.retry_policy
        return not (policy and 0 < policy.maximum_attempts <= info.attempt)

    async def _still_pending(self) -> bool | None:
        """Whether the server still has the activity pending, None if it can't say."""
        info = activity.info()
        if info.workflow_id is None:
            return None
        try:
            handle = activity.client().get_workflow_handle(
                info.workflow_id, run_id=info.workflow_run_id
            )
            description = await asyncio.wait_for(handle.describe(), _DESCRIBE_TIMEOUT)
        except Exception:
            activity.logger.warning(
                "Could not describe the workflow to tell whether a retry will "
                "continue background response %s, so it is left running",
                self.response_id,
                exc_info=True,
            )
            return None
        if description.status in _CLOSED:
            return False
        return any(
            pending.activity_id == info.activity_id
            and pending.state
            != PendingActivityState.PENDING_ACTIVITY_STATE_CANCEL_REQUESTED
            for pending in description.raw_description.pending_activities
        )

    async def _continue(self) -> Response | None:
        """The response an earlier attempt recorded, unless it can't give the answer."""
        if self.response_id is None:
            return None
        try:
            response = await self._retrieve(self.response_id)
        except NotFoundError:
            # Deleted, or in another project.
            response = None
        if response is not None and (
            response.status in _RUNNING or response.status == "completed"
        ):
            activity.logger.debug("Continuing background response %s", response.id)
            return response
        # Failed, ended incomplete, cancelled or gone: start over, as a retry without
        # background mode does.
        self.response_id = None
        self.running = False
        return None

    async def _start(self, kwargs: dict[str, Any]) -> Response:
        # An attempt that ends while this request is under way never learns the ID, so
        # a response that OpenAI has already accepted runs unread, as it would if the
        # Worker crashed at that moment.
        response = cast(Response, await cast(Any, self._responses).create(**kwargs))
        self.response_id = response.id
        self.running = True
        if not activity.info().is_local:
            # Now rather than at the timer's next heartbeat. Local activities record no
            # heartbeats.
            activity.heartbeat(*self.heartbeat_details())
        activity.logger.debug("Started background response %s", response.id)
        return response

    async def _wait(self, response: Response) -> Response:
        delay = _FIRST_POLL
        while response.status in _RUNNING:
            await asyncio.sleep(delay)
            delay = min(delay * 2, _LONGEST_POLL)
            try:
                response = await self._retrieve(response.id)
            except NotFoundError:
                # Nothing is left to cancel. The 404 fails the call as a non-retryable
                # OpenAI error, unlike one at the start of an attempt, which starts over.
                self.running = False
                raise
        self.running = False
        if response.status == "cancelled":
            # Not by this attempt, which only cancels a response when it stops waiting.
            # The Agents SDK would take the response for a finished answer.
            raise ApplicationError(
                f"OpenAI background response {response.id} was cancelled before it "
                "finished. A retry starts a new response.",
                type="OpenAIBackgroundResponseCancelled",
            )
        if (
            response.status == "failed"
            and response.error is not None
            and response.error.code not in _RETRYABLE_FAILURES
        ):
            # The Agents SDK raises a failed response as retryable, and each retry would
            # start a new response that fails the same way.
            raise ApplicationError(
                f"OpenAI background response {response.id} failed with "
                f"{response.error.code}: {response.error.message}",
                type="OpenAIBackgroundResponseFailed",
                non_retryable=True,
            )
        # Completed, incomplete, or failed with a code that a retry may not meet: the
        # Agents SDK handles it as it handles a response without background mode.
        return response

    async def _retrieve(self, response_id: str) -> Response:
        return cast(
            Response,
            await cast(Any, self._responses).retrieve(
                response_id, **self._read_options
            ),
        )


def _earlier_response_id() -> str | None:
    """The background response that an earlier attempt of this activity recorded."""
    for detail in activity.info().heartbeat_details:
        if isinstance(detail, Mapping):
            response_id = cast(Mapping[str, Any], detail).get(_RESPONSE_ID_KEY)
            if isinstance(response_id, str):
                return response_id
    return None


class _Responses:
    """``client.responses`` with ``create`` going to the attempt's background response."""

    def __init__(self, responses: AsyncResponses, background: BackgroundResponse):
        self._responses = responses
        self._background = background

    def __getattr__(self, name: str) -> Any:
        return getattr(self._responses, name)

    async def create(self, **kwargs: Any) -> Response:
        return await self._background.create(kwargs)


class _Client:
    """An OpenAI client with its ``responses`` replaced."""

    def __init__(self, client: AsyncOpenAI, responses: _Responses) -> None:
        self._client = client
        self.responses = responses

    def __getattr__(self, name: str) -> Any:
        """Read any other attribute, such as ``base_url``, from the client."""
        return getattr(self._client, name)
