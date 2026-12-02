"""Model calls in OpenAI's background mode, which a retried model activity continues."""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import json
import re
import uuid
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio
from agents import (
    Agent,
    ModelResponse,
    ModelSettings,
    OpenAIChatCompletionsModel,
    OpenAIProvider,
    OpenAIResponsesWSModel,
    Runner,
    Usage,
)
from agents.exceptions import ModelBehaviorError
from agents.models import _openai_shared
from openai import AsyncOpenAI
from openai.types.responses import ResponseOutputMessage, ResponseOutputText

from temporalio import activity, workflow
from temporalio.activity import ActivityCancellationDetails
from temporalio.api.enums.v1 import PendingActivityState
from temporalio.api.enums.v1 import WorkflowExecutionStatus as ApiWorkflowStatus
from temporalio.client import (
    Client,
    WorkflowExecutionStatus,
    WorkflowFailureError,
    WorkflowHandle,
)
from temporalio.common import RetryPolicy
from temporalio.exceptions import ApplicationError
from temporalio.openai_agents import (
    ModelActivityParameters,
    _background_responses,
    _invoke_model_activity,
)
from temporalio.openai_agents._invoke_model_activity import (
    ActivityModelInput,
    ModelActivity,
    ModelTracingInput,
)
from temporalio.openai_agents.testing import AgentEnvironment
from temporalio.testing import ActivityEnvironment
from temporalio.workflow import ActivityCancellationType
from tests.helpers import assert_eventually, new_worker

if TYPE_CHECKING:
    # Imported where used: the workflow sandbox re-imports this module.
    import httpx2

BACKGROUND = ModelSettings(extra_args={"background": True})


@dataclass
class Job:
    """A response that the fake Responses API runs."""

    id: str
    status: str = "queued"
    # While held, reads report in_progress; afterwards the response ends as final.
    held: bool = False
    final: str = "completed"
    error_code: str = "server_error"

    def advance(self) -> None:
        if self.status == "queued":
            self.status = "in_progress"
        elif self.status == "in_progress" and not self.held:
            self.status = self.final

    def body(self) -> dict[str, Any]:
        completed = self.status == "completed"
        return {
            "id": self.id,
            "object": "response",
            "created_at": 0,
            "model": "gpt-4o",
            "status": self.status,
            "background": True,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "output": (
                [
                    {
                        "type": "message",
                        "id": f"msg_{self.id}",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": "Done.", "annotations": []}
                        ],
                    }
                ]
                if completed
                else []
            ),
            "error": (
                {"code": self.error_code, "message": "The response failed."}
                if self.status == "failed"
                else None
            ),
            "incomplete_details": (
                {"reason": "max_output_tokens"} if self.status == "incomplete" else None
            ),
            "usage": (
                {
                    "input_tokens": 3,
                    "output_tokens": 5,
                    "total_tokens": 8,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                }
                if completed
                else None
            ),
        }


class FakeResponsesAPI:
    """An in-memory OpenAI Responses API that runs background responses as jobs."""

    def __init__(self) -> None:
        import httpx2

        self.jobs: dict[str, Job] = {}
        self.creates: list[dict[str, Any]] = []
        self.reads: list[httpx2.Request] = []
        self.cancels: list[httpx2.Request] = []
        # Applied to each new background response.
        self.hold = False
        self.final = "completed"
        self.error_code = "server_error"
        # Status codes to answer the next reads and cancels with.
        self.read_errors: list[int] = []
        self.cancel_errors: list[int] = []
        self._ids = itertools.count(1)
        self.http_client = httpx2.AsyncClient(
            transport=httpx2.MockTransport(self.handle)
        )
        self.client = AsyncOpenAI(
            api_key="not-a-real-key",
            base_url="https://openai.invalid/v1",
            http_client=self.http_client,
            max_retries=0,
        )

    def release(self) -> None:
        """Let every response finish, including any created later, so that a test
        waiting for the workflow's result can't wait forever."""
        self.hold = False
        for job in self.jobs.values():
            job.held = False

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        import httpx2

        def error(status: int) -> httpx2.Response:
            return httpx2.Response(
                status,
                json={
                    "error": {"message": "error", "type": "error", "code": None},
                },
            )

        if request.method == "POST" and request.url.path == "/v1/responses":
            body = json.loads(request.content)
            self.creates.append(body)
            created = Job(
                id=f"resp_{next(self._ids)}",
                held=self.hold,
                final=self.final,
                error_code=self.error_code,
            )
            if not body.get("background"):
                created.status = "completed"
            self.jobs[created.id] = created
            return httpx2.Response(200, json=created.body())
        match = re.fullmatch(r"/v1/responses/([^/]+)(/cancel)?", request.url.path)
        assert match, f"unexpected request {request.method} {request.url.path}"
        cancelling = match[2] is not None
        (self.cancels if cancelling else self.reads).append(request)
        errors = self.cancel_errors if cancelling else self.read_errors
        if errors:
            return error(errors.pop(0))
        job = self.jobs.get(match[1])
        if job is None:
            return error(404)
        if cancelling:
            job.status = "cancelled"
        else:
            job.advance()
        return httpx2.Response(200, json=job.body())


class FakeTemporalClient:
    """Answers an attempt's DescribeWorkflowExecution."""

    def __init__(
        self, status: WorkflowExecutionStatus, state: PendingActivityState.ValueType
    ) -> None:
        self.status = status
        # The activity's state, or 0 when it isn't pending.
        self.state = state

    def get_workflow_handle(
        self,
        workflow_id: str,  # type: ignore[reportUnusedParameter]
        *,
        run_id: str | None = None,  # type: ignore[reportUnusedParameter]
    ) -> FakeTemporalClient:
        return self

    async def describe(self) -> Any:
        pending = [SimpleNamespace(activity_id="test", state=self.state)]
        return SimpleNamespace(
            status=self.status,
            raw_description=SimpleNamespace(
                pending_activities=pending if self.state else []
            ),
        )


def response_ids(requests: list[httpx2.Request]) -> list[str]:
    return [request.url.path.split("/")[3] for request in requests]


@pytest_asyncio.fixture
async def api(monkeypatch: pytest.MonkeyPatch) -> AsyncGenerator[FakeResponsesAPI]:
    """A fake Responses API behind the plugin's default client, polled quickly."""
    fake = FakeResponsesAPI()
    monkeypatch.setattr(_openai_shared, "_default_openai_client", fake.client)
    monkeypatch.setattr(_background_responses, "_FIRST_POLL", 0.01)
    monkeypatch.setattr(_background_responses, "_LONGEST_POLL", 0.05)
    yield fake
    await fake.http_client.aclose()


def recorded(response_id: str) -> tuple[dict[str, str]]:
    """The heartbeat details that record ``response_id``."""
    return ({"background_response_id": response_id},)


def activity_env(
    *,
    details: tuple[Any, ...] = (),
    is_local: bool = False,
    heartbeat_timeout: timedelta | None = None,
    client: Any = None,
    attempt: int = 1,
    retry_policy: RetryPolicy | None = None,
) -> tuple[ActivityEnvironment, list[tuple[Any, ...]]]:
    """An activity environment for an attempt, and the heartbeats it records.

    ``client`` stands in for the Temporal client that ``activity.client()`` returns.
    """
    env = ActivityEnvironment(client=client)
    env.info = dataclasses.replace(
        env.info,
        heartbeat_details=list(details),
        is_local=is_local,
        heartbeat_timeout=heartbeat_timeout,
        attempt=attempt,
        retry_policy=retry_policy,
    )
    heartbeats: list[tuple[Any, ...]] = []
    env.on_heartbeat = lambda *details: heartbeats.append(details)
    return env, heartbeats


def model_input(settings: ModelSettings = BACKGROUND) -> ActivityModelInput:
    return ActivityModelInput(
        model_name="gpt-4o",
        input="Review the findings.",
        model_settings=settings,
        tracing=ModelTracingInput.DISABLED,
    )


def output_text(response: ModelResponse) -> str:
    (message,) = response.output
    assert isinstance(message, ResponseOutputMessage)
    (content,) = message.content
    assert isinstance(content, ResponseOutputText)
    return content.text


async def until(
    condition: Callable[[], object], timeout: timedelta = timedelta(seconds=10)
) -> None:
    async def check() -> None:
        assert condition()

    await assert_eventually(check, timeout=timeout, interval=timedelta(milliseconds=10))


def start(
    env: ActivityEnvironment, activity: ModelActivity, settings: ModelSettings
) -> asyncio.Task[ModelResponse]:
    return asyncio.create_task(
        env.run(activity.invoke_model_activity, model_input(settings))
    )


@pytest.mark.parametrize(
    "settings",
    [BACKGROUND, ModelSettings(extra_body={"background": True})],
    ids=["extra_args", "extra_body"],
)
async def test_background_call_waits_for_the_response(
    api: FakeResponsesAPI, settings: ModelSettings
):
    """The activity starts the response, records its ID and returns it once it ends."""
    env, heartbeats = activity_env()
    response = await env.run(
        ModelActivity().invoke_model_activity, model_input(settings)
    )

    assert output_text(response) == "Done."
    assert response.response_id == "resp_1"
    assert response.usage.total_tokens == 8
    assert [create["background"] for create in api.creates] == [True]
    assert heartbeats == [recorded("resp_1")]
    assert response_ids(api.reads) == ["resp_1", "resp_1"]
    assert api.cancels == []


@pytest.mark.parametrize("status", ["queued", "in_progress", "completed"])
async def test_retry_continues_the_earlier_response(api: FakeResponsesAPI, status: str):
    """A retry waits for the response an earlier attempt recorded instead of starting
    one, and returns it at once if it has completed."""
    api.jobs["resp_old"] = Job("resp_old", status=status)
    env, heartbeats = activity_env(details=recorded("resp_old"))
    response = await env.run(ModelActivity().invoke_model_activity, model_input())

    assert response.response_id == "resp_old"
    assert output_text(response) == "Done."
    assert api.creates == []
    assert heartbeats == []


@pytest.mark.parametrize("status", ["failed", "incomplete", "cancelled", "gone"])
async def test_retry_starts_over_when_the_earlier_response_cant_answer(
    api: FakeResponsesAPI, status: str
):
    """A retry starts a new response, as one without background mode does, when the
    recorded one failed, ended incomplete, was cancelled or is gone."""
    if status != "gone":
        api.jobs["resp_old"] = Job("resp_old", status=status)
    env, heartbeats = activity_env(details=recorded("resp_old"))
    response = await env.run(ModelActivity().invoke_model_activity, model_input())

    assert response.response_id == "resp_1"
    assert len(api.creates) == 1
    assert heartbeats == [recorded("resp_1")]
    assert api.cancels == []


NOT_FOUND = ActivityCancellationDetails(not_found=True)
# Core's own timer, after the server's timeout, gives both reasons.
LOCAL_TIMEOUT = ActivityCancellationDetails(timed_out=True, not_found=True)
RUNNING = WorkflowExecutionStatus.RUNNING
# A status that isn't closed, which the SDK's own enum doesn't have yet.
PAUSED = ApiWorkflowStatus.WORKFLOW_EXECUTION_STATUS_PAUSED
NOT_PENDING = PendingActivityState.PENDING_ACTIVITY_STATE_UNSPECIFIED
SCHEDULED = PendingActivityState.PENDING_ACTIVITY_STATE_SCHEDULED
CANCEL_REQUESTED = PendingActivityState.PENDING_ACTIVITY_STATE_CANCEL_REQUESTED


@pytest.mark.parametrize(
    ("details", "server", "cancelled"),
    [
        (ActivityCancellationDetails(cancel_requested=True), None, True),
        (ActivityCancellationDetails(cancel_requested=True, paused=True), None, True),
        (ActivityCancellationDetails(worker_shutdown=True), None, False),
        (ActivityCancellationDetails(paused=True), None, False),
        (ActivityCancellationDetails(reset=True), None, False),
        (NOT_FOUND, (WorkflowExecutionStatus.CANCELED, SCHEDULED), True),
        (NOT_FOUND, (RUNNING, NOT_PENDING), True),
        (NOT_FOUND, (RUNNING, CANCEL_REQUESTED), True),
        (NOT_FOUND, (RUNNING, SCHEDULED), False),
        (NOT_FOUND, (PAUSED, SCHEDULED), False),
        (LOCAL_TIMEOUT, (RUNNING, NOT_PENDING), True),
        (LOCAL_TIMEOUT, (RUNNING, SCHEDULED), False),
        (NOT_FOUND, None, False),
    ],
    ids=[
        "cancel-requested",
        "cancel-requested-and-paused",
        "worker-shutdown",
        "paused",
        "reset",
        "not-found-workflow-closed",
        "not-found-activity-gone",
        "not-found-activity-cancel-requested",
        "not-found-retry-pending",
        "not-found-workflow-paused",
        "local-timeout-no-retry",
        "local-timeout-retry-pending",
        "not-found-no-answer",
    ],
)
async def test_the_response_is_cancelled_only_when_no_attempt_will_continue_it(
    api: FakeResponsesAPI,
    caplog: pytest.LogCaptureFixture,
    details: ActivityCancellationDetails,
    server: tuple[WorkflowExecutionStatus, PendingActivityState.ValueType] | None,
    cancelled: bool,
):
    """A cancel the workflow requested cancels the response, and a shutdown, pause or
    reset leaves it for the next attempt. A not found comes both from a closed workflow
    and from a timeout that a retry follows, so the attempt asks the server, and leaves
    the response if the server can't say."""
    api.hold = True
    client = None if server is None else FakeTemporalClient(*server)
    env, _ = activity_env(client=client)
    task = start(env, ModelActivity(), BACKGROUND)
    await until(lambda: api.reads)
    env.cancel(details)
    with pytest.raises(asyncio.CancelledError):
        await task

    assert response_ids(api.cancels) == (["resp_1"] if cancelled else [])
    asked_in_vain = details.not_found and server is None
    assert ("Could not describe the workflow" in caplog.text) is asked_in_vain


@pytest.mark.parametrize(
    ("status", "error_type", "non_retryable", "cancelled"),
    [
        (503, "APIStatusError", False, False),
        (400, "APIStatusError", True, True),
        (404, "APIStatusError", True, False),
    ],
    ids=["retryable", "non-retryable", "deleted"],
)
async def test_an_error_while_polling_fails_the_attempt(
    api: FakeResponsesAPI,
    status: int,
    error_type: str,
    non_retryable: bool,
    cancelled: bool,
):
    """A poll error fails the attempt as other OpenAI errors do. After a retryable one
    the response is left for the retry; after a non-retryable one, none follows, so it
    is cancelled. A response deleted while polled fails the call, with nothing left to
    cancel."""
    api.hold = True
    env, _ = activity_env()
    task = start(env, ModelActivity(), BACKGROUND)
    await until(lambda: api.reads)
    api.read_errors.append(status)
    with pytest.raises(ApplicationError) as err:
        await task

    assert err.value.type == error_type
    assert err.value.non_retryable is non_retryable
    assert response_ids(api.cancels) == (["resp_1"] if cancelled else [])


@pytest.mark.parametrize(
    ("attempt", "ended_by", "cancelled"),
    [
        (3, "error", True),
        (3, "worker_shutdown", True),
        (3, "paused", False),
        (3, "reset", False),
        (2, "error", False),
        (2, "worker_shutdown", False),
    ],
    ids=[
        "last-error",
        "last-worker-shutdown",
        "last-paused",
        "last-reset",
        "earlier-error",
        "earlier-worker-shutdown",
    ],
)
async def test_the_last_attempt_cancels_the_response(
    api: FakeResponsesAPI, attempt: int, ended_by: str, cancelled: bool
):
    """The retry policy allows three attempts. A failure or a Worker shutdown on the
    third leaves no retry to continue the response, so it is cancelled. A paused or
    reset activity runs again and continues it."""
    api.hold = True
    env, _ = activity_env(attempt=attempt, retry_policy=RetryPolicy(maximum_attempts=3))
    task = start(env, ModelActivity(), BACKGROUND)
    await until(lambda: api.reads)
    if ended_by == "error":
        api.read_errors.append(503)
        with pytest.raises(ApplicationError):
            await task
    else:
        env.cancel(ActivityCancellationDetails(**{ended_by: True}))
        with pytest.raises(asyncio.CancelledError):
            await task

    assert response_ids(api.cancels) == (["resp_1"] if cancelled else [])


async def test_a_failed_cancel_is_logged(
    api: FakeResponsesAPI, caplog: pytest.LogCaptureFixture
):
    """A cancel that fails is logged, and the attempt still ends with its own cancel."""
    api.hold = True
    api.cancel_errors.append(500)
    env, _ = activity_env()
    task = start(env, ModelActivity(), BACKGROUND)
    await until(lambda: api.reads)
    env.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert response_ids(api.cancels) == ["resp_1"]
    assert "Could not cancel background response resp_1" in caplog.text


@pytest.mark.parametrize("earlier", [False, True], ids=["started", "continued"])
async def test_timer_heartbeats_keep_the_response_id(
    api: FakeResponsesAPI, earlier: bool
):
    """Each heartbeat replaces the details the next attempt gets, so the timer resends
    the ID, from the start of an attempt that continues an earlier one's response."""
    api.hold = True
    response_id = "resp_1"
    details: tuple[Any, ...] = ()
    if earlier:
        response_id = "resp_old"
        api.jobs[response_id] = Job(response_id, status="in_progress", held=True)
        details = recorded(response_id)
    env, heartbeats = activity_env(
        details=details, heartbeat_timeout=timedelta(milliseconds=100)
    )
    task = start(env, ModelActivity(), BACKGROUND)
    await until(lambda: len(heartbeats) >= 4)
    api.release()
    await task

    first = heartbeats.index(recorded(response_id))
    assert all(heartbeat == recorded(response_id) for heartbeat in heartbeats[first:])
    if earlier:
        assert first == 0


async def test_local_activity_cancels_the_response_whenever_it_stops(
    api: FakeResponsesAPI,
):
    """A local activity records no heartbeats, so no retry can continue the response,
    and an attempt that stops early cancels it."""
    api.hold = True
    env, heartbeats = activity_env(is_local=True)
    task = start(env, ModelActivity(), BACKGROUND)
    await until(lambda: api.reads)
    env.cancel(ActivityCancellationDetails(timed_out=True))
    with pytest.raises(asyncio.CancelledError):
        await task

    assert heartbeats == []
    assert response_ids(api.cancels) == ["resp_1"]


async def test_reads_and_cancels_repeat_the_request_options(api: FakeResponsesAPI):
    """Reads ask for the fields the create included, and reads and cancels send its
    headers and query, which a gateway may need, each with its own short timeout."""
    api.hold = True
    settings = ModelSettings(
        extra_args={"background": True},
        extra_headers={"x-gateway-key": "key"},
        extra_query={"api-version": "1"},
        response_include=["reasoning.encrypted_content"],
    )
    env, _ = activity_env()
    task = start(env, ModelActivity(), settings)
    await until(lambda: api.reads)
    env.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert api.reads and api.cancels
    for request in [*api.reads, *api.cancels]:
        assert request.headers["x-gateway-key"] == "key"
        assert request.url.params["api-version"] == "1"
    for request in api.reads:
        assert "reasoning.encrypted_content" in str(request.url)
        assert request.extensions["timeout"]["read"] == 30.0
    for request in api.cancels:
        assert request.extensions["timeout"]["read"] == 5.0


@pytest.mark.parametrize("code", ["server_error", "rate_limit_exceeded"])
async def test_failed_response_fails_as_without_background_mode(
    api: FakeResponsesAPI, code: str
):
    """For a failure that a retry may not meet, the Agents SDK raises its usual
    retryable error."""
    api.final = "failed"
    api.error_code = code
    env, _ = activity_env()
    with pytest.raises(ModelBehaviorError):
        await env.run(ModelActivity().invoke_model_activity, model_input())

    assert api.cancels == []


@pytest.mark.parametrize("code", ["invalid_prompt", "invalid_image_url"])
async def test_response_failed_by_its_request_fails_the_call(
    api: FakeResponsesAPI, code: str
):
    """A retry sends the same request, which would fail the same way and start a new
    response each time, so the call fails without one."""
    api.final = "failed"
    api.error_code = code
    env, _ = activity_env()
    with pytest.raises(ApplicationError) as err:
        await env.run(ModelActivity().invoke_model_activity, model_input())

    assert err.value.type == "OpenAIBackgroundResponseFailed"
    assert err.value.non_retryable
    assert code in str(err.value)
    assert api.cancels == []


async def test_response_cancelled_elsewhere_fails_the_attempt(api: FakeResponsesAPI):
    """The Agents SDK would take a cancelled response for a finished answer, so the
    attempt fails, and its retry starts a new response."""
    api.final = "cancelled"
    env, _ = activity_env()
    with pytest.raises(ApplicationError) as err:
        await env.run(ModelActivity().invoke_model_activity, model_input())

    assert err.value.type == "OpenAIBackgroundResponseCancelled"
    assert not err.value.non_retryable


@pytest.mark.parametrize("call", ["without-background", "custom-provider"])
async def test_other_calls_are_sent_as_they_are(api: FakeResponsesAPI, call: str):
    """Calls without background mode, and calls through a custom model provider, send
    one request and record nothing, as before."""
    activity = ModelActivity()
    settings = ModelSettings()
    if call == "custom-provider":
        activity = ModelActivity(OpenAIProvider(openai_client=api.client))
        settings = BACKGROUND
    env, heartbeats = activity_env()
    await env.run(activity.invoke_model_activity, model_input(settings))

    assert len(api.creates) == 1
    assert api.reads == []
    assert heartbeats == []


@pytest.mark.parametrize(
    "model_class",
    [OpenAIChatCompletionsModel, OpenAIResponsesWSModel],
    ids=["chat-completions", "websocket"],
)
async def test_other_default_models_get_background_as_outside_temporal(
    api: FakeResponsesAPI, monkeypatch: pytest.MonkeyPatch, model_class: type[Any]
):
    """When the default provider resolves Chat Completions or the websocket transport,
    the model gets ``background`` unchanged and the plugin records nothing."""
    if model_class is OpenAIChatCompletionsModel:
        monkeypatch.setattr(_openai_shared, "_use_responses_by_default", False)
    else:
        monkeypatch.setattr(_openai_shared, "_use_responses_websocket_by_default", True)
    calls: list[ModelSettings] = []

    async def get_response(self: Any, **kwargs: Any) -> ModelResponse:  # type: ignore[reportUnusedParameter]
        calls.append(kwargs["model_settings"])
        return ModelResponse(output=[], usage=Usage(), response_id=None)

    monkeypatch.setattr(model_class, "get_response", get_response)
    env, heartbeats = activity_env()
    await env.run(ModelActivity().invoke_model_activity, model_input())

    assert [settings.extra_args for settings in calls] == [{"background": True}]
    assert api.creates == [] and api.reads == []
    assert heartbeats == []


async def test_background_call_keeps_the_model_the_worker_started_with(
    api: FakeResponsesAPI, monkeypatch: pytest.MonkeyPatch
):
    """The wrapped client gets the HTTP Responses model the default provider resolved,
    even if the global defaults change after the Worker starts."""
    activity = ModelActivity()
    monkeypatch.setattr(_openai_shared, "_use_responses_websocket_by_default", True)
    env, heartbeats = activity_env()
    response = await env.run(activity.invoke_model_activity, model_input())

    assert output_text(response) == "Done."
    assert len(api.creates) == 1
    assert heartbeats == [recorded("resp_1")]


@workflow.defn
class BackgroundAgentWorkflow:
    @workflow.run
    async def run(self) -> str:
        agent = Agent[None](
            name="Reviewer",
            instructions="Review the findings.",
            model="gpt-4o",
            model_settings=BACKGROUND,
        )
        result = await Runner.run(agent, "Review the findings.")
        return result.final_output


async def details_on_server(client: Client, handle: WorkflowHandle[Any, Any]) -> Any:
    """The model activity's heartbeat details, as the server has them."""
    description = await handle.describe()
    pending_activities = description.raw_description.pending_activities
    assert len(pending_activities) == 1
    (pending,) = pending_activities
    return await client.data_converter.decode(pending.heartbeat_details.payloads)


async def test_another_worker_continues_the_response_after_a_shutdown(
    client: Client, api: FakeResponsesAPI
):
    """The Worker shuts down while the response runs. The retry, on another Worker,
    reads the ID from the server and waits for the same response."""
    api.hold = True
    task_queue = str(uuid.uuid4())
    async with AgentEnvironment(
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            heartbeat_timeout=timedelta(seconds=2),
        )
    ) as env:
        client = env.applied_on_client(client)

        async def id_on_server() -> None:
            assert await details_on_server(client, handle) == list(recorded("resp_1"))

        # Uncached, as in the streaming shutdown test: evicting a workflow that waits in
        # Runner.run makes the Agents SDK log a ContextVar error, with or without
        # background mode.
        async with new_worker(
            client,
            BackgroundAgentWorkflow,
            task_queue=task_queue,
            max_cached_workflows=0,
        ):
            handle = await client.start_workflow(
                BackgroundAgentWorkflow.run,
                id=f"openai-background-shutdown-{uuid.uuid4()}",
                task_queue=task_queue,
            )
            await assert_eventually(id_on_server)
        # The shutdown's failure report keeps the ID.
        await assert_eventually(id_on_server)
        assert api.cancels == []

        reads = len(api.reads)
        async with new_worker(
            client,
            BackgroundAgentWorkflow,
            task_queue=task_queue,
            max_cached_workflows=0,
        ):
            await until(lambda: len(api.reads) > reads)
            api.release()
            assert await handle.result() == "Done."

    assert len(api.creates) == 1
    assert api.cancels == []


async def test_retry_after_an_attempt_timeout_continues_the_response(
    client: Client, api: FakeResponsesAPI, monkeypatch: pytest.MonkeyPatch
):
    """An attempt times out while the response runs. The timeout reaches it as not
    found, the same reason a closed workflow gives; the server still has the activity
    pending, so the attempt leaves the response and the retry continues it."""
    api.hold = True
    # Why each attempt that waited for the response ended, once it has.
    ended: list[ActivityCancellationDetails | None] = []
    get_background_response = _invoke_model_activity._get_background_response

    async def recording_why_it_ended(*args: Any) -> ModelResponse:
        try:
            return await get_background_response(*args)
        finally:
            ended.append(activity.cancellation_details())

    monkeypatch.setattr(
        _invoke_model_activity, "_get_background_response", recording_why_it_ended
    )
    async with AgentEnvironment(
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=3),
            heartbeat_timeout=timedelta(seconds=1),
            retry_policy=RetryPolicy(initial_interval=timedelta(milliseconds=200)),
        )
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(client, BackgroundAgentWorkflow) as worker:
            handle = await client.start_workflow(
                BackgroundAgentWorkflow.run,
                id=f"openai-background-timeout-{uuid.uuid4()}",
                task_queue=worker.task_queue,
            )

            # Core's own timer fires 5 s after the server's, at the latest.
            await until(lambda: ended, timeout=timedelta(seconds=15))
            first = ended[0]
            assert first is not None and first.not_found
            assert not first.cancel_requested
            assert await details_on_server(client, handle) == list(recorded("resp_1"))
            api.release()
            assert await handle.result() == "Done."

    assert len(api.creates) == 1
    assert api.cancels == []


@pytest.mark.parametrize(
    "cancellation_type",
    [
        ActivityCancellationType.TRY_CANCEL,
        ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
    ],
    ids=["try-cancel", "wait-cancellation-completed"],
)
async def test_cancelling_the_workflow_cancels_the_response(
    client: Client,
    api: FakeResponsesAPI,
    cancellation_type: ActivityCancellationType,
):
    """A cancelled workflow cancels the response. Under TRY_CANCEL the workflow closes
    before the attempt hears of the cancel, so the attempt learns it from the server;
    with WAIT_CANCELLATION_COMPLETED the workflow waits for the cancel."""
    api.hold = True
    async with AgentEnvironment(
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30),
            heartbeat_timeout=timedelta(seconds=2),
            cancellation_type=cancellation_type,
        )
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(client, BackgroundAgentWorkflow) as worker:
            handle = await client.start_workflow(
                BackgroundAgentWorkflow.run,
                id=f"openai-background-cancel-{uuid.uuid4()}",
                task_queue=worker.task_queue,
            )
            await until(lambda: api.reads)
            await handle.cancel()
            with pytest.raises(WorkflowFailureError):
                await handle.result()
            await until(lambda: api.cancels)

    assert len(api.creates) == 1
    assert response_ids(api.cancels) == ["resp_1"]


async def test_local_activity_waits_for_the_response(
    client: Client, api: FakeResponsesAPI
):
    """A local activity can't record the ID, but it still waits for the response."""
    async with AgentEnvironment(
        model_params=ModelActivityParameters(
            start_to_close_timeout=timedelta(seconds=30), use_local_activity=True
        )
    ) as env:
        client = env.applied_on_client(client)
        async with new_worker(client, BackgroundAgentWorkflow) as worker:
            result = await client.execute_workflow(
                BackgroundAgentWorkflow.run,
                id=f"openai-background-local-{uuid.uuid4()}",
                task_queue=worker.task_queue,
            )

    assert result == "Done."
    assert len(api.creates) == 1
    assert api.reads
    assert api.cancels == []
