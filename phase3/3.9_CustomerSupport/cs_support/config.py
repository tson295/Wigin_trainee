"""Đường dẫn và cấu hình model theo vai trò, đọc từ .env ở gốc repo.

Mỗi vai trò (orchestrator, agent, judge, responder) có thể dùng model/provider riêng:

    CS_ORCH_MODEL=claude-sonnet-5-5   CS_ORCH_EFFORT=low
    CS_ORCH_MODEL=cs-sft              CS_ORCH_API_URL=http://127.0.0.1:8000/v1/chat/completions

Provider suy ra từ tên model: `claude-*` → Anthropic SDK; còn lại → endpoint
Chat Completions-compatible tại LLM_API_URL / CS_<ROLE>_API_URL (Qwen2.5-3B tự host qua vLLM).
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_DIR = Path(__file__).resolve().parent
ASSIGNMENT_DIR = PACKAGE_DIR.parent
REPO_ROOT = ASSIGNMENT_DIR.parents[1]
OUTPUT_DIR = ASSIGNMENT_DIR / 'outputs'
TRACE_DIR = OUTPUT_DIR / 'traces'
CACHE_DIR = ASSIGNMENT_DIR / '.cache'

load_dotenv(REPO_ROOT / '.env', override=False)

DEFAULT_MODEL = 'claude-opus-5-5'
ROLES = ('orch', 'agent', 'judge', 'responder')


@dataclass(frozen=True)
class ModelSpec:
    model: str
    provider: str  # 'anthropic' | 'openai_compat'
    effort: str | None = None  # Anthropic output_config.effort / OpenAI reasoning_effort
    api_url: str | None = None

    @property
    def label(self) -> str:
        return f'{self.model}@{self.effort}' if self.effort else self.model


def provider_for(model: str) -> str:
    return 'anthropic' if model.startswith('claude-') else 'openai_compat'


def model_spec(role: str, model: str | None = None, effort: str | None = None) -> ModelSpec:
    """Model cho một vai trò; tham số truyền vào > CS_<ROLE>_MODEL > CS_MODEL > mặc định."""
    if role not in ROLES:
        raise ValueError(f'role phải là một trong {ROLES}')
    prefix = f'CS_{role.upper()}_'
    model = model or os.getenv(prefix + 'MODEL') or os.getenv('CS_MODEL') or DEFAULT_MODEL
    effort = effort or os.getenv(prefix + 'EFFORT') or os.getenv('CS_EFFORT') or None
    provider = provider_for(model)
    api_url = os.getenv(prefix + 'API_URL') or os.getenv('LLM_API_URL') if provider == 'openai_compat' else None
    return ModelSpec(model=model, provider=provider, effort=effort, api_url=api_url)


def anthropic_api_key() -> str | None:
    # `Claude_api` là tên biến đang có trong .env của repo; ưu tiên tên chuẩn của SDK.
    return os.getenv('ANTHROPIC_API_KEY') or os.getenv('Claude_api')


def openai_compat_api_key(role: str | None = None) -> str | None:
    if role:
        key = os.getenv(f'CS_{role.upper()}_API_KEY')
        if key:
            return key
    return os.getenv('LLM_API_KEY') or os.getenv('OPENAI_API_KEY')
