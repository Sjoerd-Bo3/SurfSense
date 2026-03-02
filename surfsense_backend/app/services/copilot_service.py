"""
GitHub Copilot CLI SDK integration for SurfSense.

Provides CopilotClientService (singleton lifecycle manager) and ChatCopilot
(LangChain BaseChatModel) to use GitHub Copilot as an LLM provider.
"""

import asyncio
import json
import logging
import os
from typing import Any, Iterator

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

logger = logging.getLogger(__name__)

_SENTINEL = object()


class CopilotClientService:
    """Singleton service for managing the GitHub Copilot CLI SDK client."""

    _client = None
    _initialized = False
    _models_cache: list | None = None

    @classmethod
    async def initialize(cls, github_token: str | None = None) -> None:
        token = github_token or os.environ.get("GITHUB_COPILOT_TOKEN")
        if not token:
            logger.info(
                "No GITHUB_COPILOT_TOKEN set — GitHub Copilot provider will be unavailable"
            )
            return

        try:
            from copilot import CopilotClient

            opts: dict[str, Any] = {"github_token": token}
            cls._client = CopilotClient(opts)
            await cls._client.start()
            cls._models_cache = await cls._client.list_models()
            cls._initialized = True
            model_names = [m.id for m in cls._models_cache] if cls._models_cache else []
            logger.info(
                "CopilotClientService initialized (%d models available: %s)",
                len(model_names),
                ", ".join(model_names[:5]),
            )
        except Exception as e:
            logger.error("Failed to initialize CopilotClientService: %s", e)
            cls._client = None
            cls._initialized = False

    @classmethod
    async def shutdown(cls) -> None:
        if cls._client:
            try:
                await cls._client.stop()
            except Exception as e:
                logger.warning("Error stopping CopilotClient: %s", e)
            cls._client = None
            cls._initialized = False
            cls._models_cache = None
            logger.info("CopilotClientService shut down")

    @classmethod
    def is_initialized(cls) -> bool:
        return cls._initialized

    @classmethod
    def get_client(cls):
        if not cls._initialized or not cls._client:
            raise RuntimeError(
                "CopilotClientService not initialized. "
                "Set GITHUB_COPILOT_TOKEN env var and restart the server."
            )
        return cls._client

    @classmethod
    def get_available_models(cls) -> list:
        return cls._models_cache or []


def _convert_messages_to_prompt(messages: list[BaseMessage]) -> str:
    """Convert LangChain messages into a single prompt string for the Copilot SDK."""
    parts = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            parts.append(f"[System]: {msg.content}")
        elif isinstance(msg, HumanMessage):
            parts.append(f"[User]: {msg.content}")
        elif isinstance(msg, AIMessage):
            text = msg.content or ""
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                tool_strs = []
                for tc in msg.tool_calls:
                    args = tc.get("args", {})
                    args_str = json.dumps(args) if isinstance(args, dict) else str(args)
                    tool_strs.append(f'{tc.get("name", "unknown")}({args_str})')
                text += "\n[Tool calls: " + ", ".join(tool_strs) + "]"
            parts.append(f"[Assistant]: {text}")
        elif isinstance(msg, ToolMessage):
            content = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
            parts.append(f"[Tool result ({msg.tool_call_id})]: {content}")
        else:
            parts.append(f"[{getattr(msg, 'type', 'unknown')}]: {msg.content}")
    return "\n\n".join(parts)


class ChatCopilot(BaseChatModel):
    """LangChain-compatible chat model backed by the GitHub Copilot CLI SDK."""

    model_config = {"arbitrary_types_allowed": True}

    model: str = "gpt-4o"
    streaming: bool = True

    _bound_tools: list[dict] | None = None
    _tool_choice: str | dict | None = None

    def __init__(
        self,
        bound_tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        object.__setattr__(self, "_bound_tools", bound_tools)
        object.__setattr__(self, "_tool_choice", tool_choice)

    @property
    def _llm_type(self) -> str:
        return "github-copilot"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model}

    def bind_tools(
        self,
        tools: list[Any],
        *,
        tool_choice: str | dict | None = None,
        **kwargs: Any,
    ) -> "ChatCopilot":
        from langchain_core.utils.function_calling import convert_to_openai_tool

        formatted_tools = []
        for tool in tools:
            if isinstance(tool, dict):
                formatted_tools.append(tool)
            else:
                try:
                    formatted_tools.append(convert_to_openai_tool(tool))
                except Exception as e:
                    logger.warning("Failed to convert tool %s: %s", tool, e)
                    continue

        return ChatCopilot(
            bound_tools=formatted_tools if formatted_tools else None,
            tool_choice=tool_choice,
            model=self.model,
            streaming=self.streaming,
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return asyncio.get_event_loop().run_until_complete(
            self._agenerate(messages, stop, run_manager, **kwargs)
        )

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        from copilot import PermissionHandler

        client = CopilotClientService.get_client()
        prompt = _convert_messages_to_prompt(messages)

        session_config: dict[str, Any] = {
            "model": self.model,
            "on_permission_request": PermissionHandler.approve_all,
            "streaming": False,
        }

        system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
        if system_msgs:
            session_config["system_message"] = {
                "mode": "replace",
                "content": "\n\n".join(str(m.content) for m in system_msgs),
            }
            prompt = _convert_messages_to_prompt(
                [m for m in messages if not isinstance(m, SystemMessage)]
            )

        session = await client.create_session(session_config)
        try:
            response = await session.send_and_wait({"prompt": prompt}, timeout=120.0)
            content = response.data.content if response else ""
            message = AIMessage(content=content)
            return ChatResult(generations=[ChatGeneration(message=message)])
        finally:
            await session.destroy()

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ):
        from copilot import PermissionHandler

        client = CopilotClientService.get_client()
        prompt = _convert_messages_to_prompt(messages)

        session_config: dict[str, Any] = {
            "model": self.model,
            "on_permission_request": PermissionHandler.approve_all,
            "streaming": True,
        }

        system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
        if system_msgs:
            session_config["system_message"] = {
                "mode": "replace",
                "content": "\n\n".join(str(m.content) for m in system_msgs),
            }
            prompt = _convert_messages_to_prompt(
                [m for m in messages if not isinstance(m, SystemMessage)]
            )

        session = await client.create_session(session_config)
        queue: asyncio.Queue = asyncio.Queue()

        def on_event(event):
            if event.type.value == "assistant.message_delta":
                queue.put_nowait(("delta", event.data.delta_content))
            elif event.type.value == "assistant.message":
                queue.put_nowait(("done", event.data.content))
            elif event.type.value == "session.idle":
                queue.put_nowait(("end", None))
            elif event.type.value == "session.error":
                queue.put_nowait(("error", getattr(event.data, "message", "Unknown error")))

        session.on(on_event)

        try:
            await session.send({"prompt": prompt})

            while True:
                try:
                    kind, data = await asyncio.wait_for(queue.get(), timeout=120.0)
                except asyncio.TimeoutError:
                    logger.warning("Copilot stream timed out after 120s")
                    break

                if kind == "delta" and data:
                    yield ChatGenerationChunk(message=AIMessageChunk(content=data))
                elif kind == "done":
                    break
                elif kind == "end":
                    break
                elif kind == "error":
                    logger.error("Copilot session error: %s", data)
                    break
        finally:
            await session.destroy()
