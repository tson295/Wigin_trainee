"""Bọc một Worker thành A2A server (A2A spec 1.0, JSON-RPC, a2a-sdk 1.3).

Giao thức giữa orchestrator và sub-agent:
- Request: A2A Message role USER, một text part media_type application/json = `AgentRequest`;
  message.metadata mang trace context (TRACE_META_KEY). Text thường cũng nhận (coi là task).
- Response: A2A Task có artifact `agent_response` (JSON `AgentResponse`); trạng thái task:
  completed → COMPLETED, failed → FAILED, input_required → INPUT_REQUIRED.
- Agent Card ở /.well-known/agent-card.json, sinh từ AgentSpec.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import json

from a2a.helpers import get_message_text, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, TaskState
from google.protobuf.json_format import MessageToDict
from pydantic import ValidationError
from starlette.applications import Starlette

from .agents import AgentSpec
from .config import ModelSpec
from .schemas import AgentRequest
from .telemetry import Tracer
from .worker import NoTools, Worker

ARTIFACT_NAME = 'agent_response'
JSON = 'application/json'


def agent_card(spec: AgentSpec, host: str = '127.0.0.1', port: int | None = None) -> AgentCard:
    return AgentCard(
        name=spec.name, description=spec.description, version='0.1.0',
        default_input_modes=[JSON, 'text/plain'], default_output_modes=[JSON],
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[AgentInterface(protocol_binding='JSONRPC',
                                             url=f'http://{host}:{port or spec.port}', protocol_version='1.0')],
        skills=[AgentSkill(id=spec.name, name=spec.title, description=spec.description,
                           tags=['customer-support', spec.name], examples=list(spec.examples),
                           input_modes=[JSON], output_modes=[JSON])],
    )


def parse_request(text: str) -> AgentRequest:
    try:
        return AgentRequest.model_validate_json(text)
    except ValidationError:
        try:
            json.loads(text)
        except json.JSONDecodeError:
            return AgentRequest(task=text)  # client gửi text thường
        raise  # là JSON nhưng sai schema → báo lỗi thay vì đoán


class WorkerExecutor(AgentExecutor):
    def __init__(self, spec: AgentSpec, model: ModelSpec, tracer: Tracer):
        self.spec, self.model, self.tracer = spec, model, tracer
        self.toolbox = NoTools()  # thay bằng MCPToolbox trong lifespan nếu agent có tool

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue=event_queue, task_id=task.id, context_id=task.context_id)
        await updater.update_status(state=TaskState.TASK_STATE_WORKING)

        meta = MessageToDict(context.message.metadata) if context.message.HasField('metadata') else {}
        with Tracer.continue_from(meta):
            try:
                request = parse_request(get_message_text(context.message))
            except ValidationError as error:
                await updater.failed(updater.new_agent_message([new_text_part(f'AgentRequest sai: {error}')]))
                return
            worker = Worker(self.spec, self.model, self.toolbox, self.tracer)
            response = await worker.run(request)

        await updater.add_artifact(parts=[new_text_part(response.model_dump_json(), media_type=JSON)],
                                   name=ARTIFACT_NAME)
        if response.status == 'completed':
            await updater.complete()
        elif response.status == 'input_required':
            await updater.requires_input()
        else:
            await updater.failed()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        raise NotImplementedError('Sub-agent không hỗ trợ cancel')


def build_app(spec: AgentSpec, model: ModelSpec, *, port: int | None = None) -> Starlette:
    """Agent có tool thì mở MCPToolbox (CS_MCP_URL hoặc tự spawn qua stdio) trong lifespan của app."""
    tracer = Tracer(f'agent-{spec.name}')
    executor = WorkerExecutor(spec, model, tracer)
    card = agent_card(spec, port=port)
    handler = DefaultRequestHandler(agent_executor=executor, task_store=InMemoryTaskStore(), agent_card=card)

    @asynccontextmanager
    async def lifespan(app):
        if not spec.tools:
            yield
            return
        from .mcp_client import MCPToolbox
        async with MCPToolbox.from_env(allowed=set(spec.tools)) as toolbox:
            executor.toolbox = toolbox
            yield

    routes = [*create_agent_card_routes(card), *create_jsonrpc_routes(handler, '/')]
    return Starlette(routes=routes, lifespan=lifespan)
