"""Phía orchestrator: khám phá sub-agent qua Agent Card và gửi AgentRequest qua A2A.

    async with AgentDirectory({'policy': 'http://127.0.0.1:9103'}) as agents:
        agents.cards['policy'].description          # đưa vào prompt orchestrator
        response = await agents.send('policy', AgentRequest(task='...'))
"""
from __future__ import annotations

import httpx
from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import get_artifact_text, get_message_text, new_text_message
from a2a.types import AgentCard, Role, SendMessageRequest, TaskState

from .agents import AGENTS
from .schemas import AgentRequest, AgentResponse
from .telemetry import Tracer

ARTIFACT_NAME = 'agent_response'


def default_urls(host: str = '127.0.0.1') -> dict[str, str]:
    return {name: f'http://{host}:{spec.port}' for name, spec in AGENTS.items()}


class AgentDirectory:
    def __init__(self, urls: dict[str, str], tracer: Tracer | None = None, timeout_s: float = 180):
        self.urls, self.tracer = urls, tracer or Tracer('orchestrator')
        # Một lượt sub-agent gồm nhiều vòng LLM + tool, cần timeout dài hơn mặc định của httpx.
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5))
        self.cards: dict[str, AgentCard] = {}
        self._clients = {}

    async def __aenter__(self) -> 'AgentDirectory':
        for name, url in self.urls.items():
            card = await A2ACardResolver(httpx_client=self._http, base_url=url).get_agent_card()
            self.cards[name] = card
            self._clients[name] = await create_client(
                agent=card, client_config=ClientConfig(streaming=False, httpx_client=self._http))
        return self

    async def __aexit__(self, *exc) -> None:
        for client in self._clients.values():
            await client.close()
        await self._http.aclose()

    async def send(self, name: str, request: AgentRequest) -> AgentResponse:
        if name not in self._clients:
            raise KeyError(f'Không có agent {name}; có: {sorted(self._clients)}')
        with self.tracer.span(name, kind='a2a', task=request.task) as span:
            message = new_text_message(request.model_dump_json(), media_type='application/json', role=Role.ROLE_USER)
            meta = Tracer.inject()
            if meta:
                message.metadata.update(meta)
            task, text = None, None
            async for chunk in self._clients[name].send_message(SendMessageRequest(message=message)):
                if chunk.HasField('task'):
                    task = chunk.task
                elif chunk.HasField('message'):
                    text = get_message_text(chunk.message)
            response = _parse(task, text)
            span.set(status=response.status, a2a_state=TaskState.Name(task.status.state) if task else None,
                     tools=[c.name for c in response.tool_calls])
            return response


def _parse(task, text: str | None) -> AgentResponse:
    if task is not None:
        for artifact in task.artifacts:
            if artifact.name == ARTIFACT_NAME:
                return AgentResponse.model_validate_json(get_artifact_text(artifact))
        reason = get_message_text(task.status.message) if task.status.HasField('message') else ''
        return AgentResponse(status='failed', summary=f'Agent không trả artifact ({TaskState.Name(task.status.state)}) {reason}'.strip())
    return AgentResponse(status='failed', summary=f'Agent trả message thay vì task: {text or ""}'[:500])
