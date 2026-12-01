import asyncio
import base64
import copy
import re
import shlex
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, override

from pydantic import AliasChoices, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    retry_if_not_exception_type,
    stop_after_attempt,
)

from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.agent_auth_resolution import (
    require_api_key_for_default_endpoint,
    ModelConnectionSpec,
    ResolvedModelConnection,
    ProviderAccess,
)
from harbor.agents.options import AgentOptions
from harbor.agents.session_id_headers import validate_session_id_headers
from harbor.agents.terminus_2.terminus_json_plain_parser import (
    TerminusJSONPlainParser,
)
from harbor.agents.terminus_2.terminus_xml_plain_parser import (
    TerminusXMLPlainParser,
)
from harbor.agents.terminus_2.tmux_session import TmuxSession
from harbor.environments.base import BaseEnvironment
from harbor.llms.base import (
    BaseLLM,
    ContextLengthExceededError,
    LLMBackend,
    LLMResponse,
    OutputLengthExceededError,
)
from harbor.llms.chat import Chat
from harbor.llms.lite_llm import LiteLLM
from harbor.llms.litellm_config import (
    LITELLM_BASE_URL_OVERRIDES,
    litellm_credential_kwargs,
    configure_litellm_debug,
    litellm_api_base,
)
from harbor.models.model_api_format import ModelApiFormat
from harbor.models.agent.context import AgentContext
from harbor.models.agent.name import AgentName
from harbor.models.agent.rollout_detail import RolloutDetail
from harbor.models.agent.trajectory_config import TrajectoryConfig
from harbor.models.trajectories import (
    Agent,
    FinalMetrics,
    Metrics,
    Observation,
    ObservationResult,
    Step,
    SubagentTrajectoryRef,
    ToolCall,
    Trajectory,
)
from harbor.models.trial.paths import EnvironmentPaths
from harbor.utils.trajectory_utils import format_trajectory_json


@dataclass
class Command:
    keystrokes: str
    duration_sec: float


def _terminal_observation_source_call_id(
    commands: list[Command], episode: int
) -> str | None:
    if len(commands) != 1:
        return None
    return f"call_{episode}_1"


@dataclass
class SubagentMetrics:
    """Metrics for subagent operations (summarization, etc.)."""

    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_tokens: int = 0
    total_cost_usd: float = 0.0


class Terminus2Options(AgentOptions):
    task_mode: bool = Field(
        default=False,
        description="Run commands as detached tasks and wait on an exit file.",
    )
    task_wait_sec: float = Field(
        default=45.0,
        description=(
            "Seconds one turn waits before handing control back. The wait "
            "returns immediately when the task exits. Starting at 45 s lets "
            "the agent abandon a stuck command; a long build doubles the next "
            "window instead of polling every 45 s."
        ),
    )
    task_wait_max_sec: float = Field(
        default=240.0,
        description=(
            "Ceiling for the per-turn wait. Each time a task is still running "
            "the next turn's budget doubles (45 -> 90 -> 180 -> 240)."
        ),
    )
    task_obs_max_bytes: int = Field(
        default=10000,
        description=(
            "Byte budget for a finished task's output, split evenly between "
            "head and tail. Matches stock termini's observation cap."
        ),
    )
    task_wait_adaptive: bool = Field(
        default=False,
        description=(
            "Wait until the task exits, stalls, or hits the cap instead of "
            "handing control back every task_wait_sec. Removes the per-poll "
            "LLM turn that made a 13-minute install cost 27 turns."
        ),
    )
    task_wait_stall_sec: float = Field(
        default=120.0,
        description=(
            "Adaptive mode only: give up after the log has not grown for this "
            "long. Single-threaded compiles can be quiet for two minutes."
        ),
    )
    task_wait_cap_sec: float = Field(
        default=300.0,
        description="Adaptive mode only: hard ceiling for one wait.",
    )
    ctl_keys_kill: bool = Field(
        default=True,
        description=(
            "Treat a lone C-c/C-z as a signal, not a command name. In task "
            "mode it kills the pending job; otherwise the key is sent to tmux "
            "without the trailing newline that turned it into `C-c: not found`."
        ),
    )
    idle_wait_mode: bool = Field(
        default=False,
        description=(
            "Empty keystrokes wait inside the harness until the terminal goes "
            "quiet, instead of bouncing back to the model for one more turn."
        ),
    )
    idle_wait_stall_sec: float = Field(
        default=60.0,
        description=(
            "Idle mode only: screen quiet this long counts as settled. The "
            "shell-prompt check returns earlier when the command finished, so "
            "this can be generous without slowing short commands down."
        ),
    )
    idle_wait_cap_sec: float = Field(
        default=300.0,
        description="Idle mode only: hard ceiling for one wait.",
    )
    sync_wait_mode: bool = Field(
        default=False,
        description=(
            "After a single foreground command is sent, keep waiting inside the "
            "harness until the shell prompt comes back (or the screen goes "
            "quiet), instead of returning at the model's duration cap and "
            "making it poll with an empty keystroke. The command still runs in "
            "the tmux shell; only the moment control returns changes."
        ),
    )
    sync_wait_stall_sec: float = Field(
        default=60.0,
        description=(
            "Sync-wait mode: screen quiet this long counts as settled. A "
            "command that keeps printing never hits this."
        ),
    )
    sync_wait_cap_sec: float = Field(
        default=300.0,
        description="Sync-wait mode: hard ceiling for one wait.",
    )
    sync_wait_min_sec: float = Field(
        default=1.0,
        description=(
            "Sync-wait mode: wait at least this long after sending, so a fast "
            "command has printed its prompt and a slow one has echoed its first "
            "line before the idle check looks at the screen."
        ),
    )
    task_tail_lines: int = Field(
        default=40,
        description="Deprecated; kept for CLI compatibility, no longer read.",
    )
    obs_slim_mode: bool = Field(
        default=False,
        description=(
            "Insert only the information the model has not already seen: "
            "drop lines repeated from the previous observation and progress "
            "noise, then spend the byte budget error-first. Insertion-side "
            "only, so the cached prompt prefix is unchanged."
        ),
    )
    obs_budget_bytes: int = Field(
        default=8192,
        description="Byte budget for one observation when obs_slim_mode is on.",
    )
    obs_keep_last_lines: int = Field(
        default=3,
        description="Always keep this many trailing lines, even if repeated.",
    )
    max_turns: int | None = Field(
        default=None,
        validation_alias=AliasChoices("max_turns", "episodes", "max_episodes"),
        description="Maximum agent turns. Omit for no practical limit.",
    )
    parser_name: str = Field(
        default="json",
        description="Response parser (json or xml).",
    )
    api_base: str | None = Field(
        default=None,
        description="LLM API base URL.",
    )
    temperature: float | None = Field(
        default=None,
        description="Sampling temperature. Omit to use the backend default.",
    )
    reasoning_effort: (
        Literal["none", "minimal", "low", "medium", "high", "xhigh", "max", "default"]
        | None
    ) = Field(
        default=None,
        description="Reasoning effort level.",
    )
    collect_rollout_details: bool = Field(
        default=False,
        description="Collect token IDs and logprobs.",
    )
    session_id: str | None = Field(
        default=None,
        description="Agent session ID.",
    )
    enable_summarize: bool = Field(
        default=True,
        description="Enable context summarization.",
    )
    proactive_summarization_threshold: int = Field(
        default=8000,
        description="Free-token threshold for proactive summarization. 0 disables it.",
    )
    max_thinking_tokens: int | None = Field(
        default=None,
        description="Max thinking tokens (min 1024).",
    )
    model_info: dict[str, Any] | None = Field(
        default=None,
        description="LiteLLM model info for custom models.",
    )
    trajectory_config: TrajectoryConfig | None = Field(
        default=None,
        description="Trajectory options (raw_content, linear_history).",
    )
    tmux_pane_width: int = Field(
        default=160,
        description="Starting tmux pane width.",
    )
    tmux_pane_height: int = Field(
        default=40,
        description="Starting tmux pane height.",
    )
    store_all_messages: bool = Field(
        default=False,
        description="Store full chat messages in trial metadata.",
    )
    record_terminal_session: bool = Field(
        default=True,
        description="Capture asciinema terminal recordings.",
    )
    interleaved_thinking: bool = Field(
        default=False,
        description="Include reasoning in subsequent chat turns.",
    )
    suppress_max_turns_warning: bool = Field(
        default=False,
        description="Suppress the max_turns limit warning.",
    )
    use_responses_api: bool = Field(
        default=False,
        description="Use the OpenAI Responses API.",
    )
    llm_backend: LLMBackend | str = Field(
        default=LLMBackend.LITELLM,
        description="LLM backend (litellm or tinker).",
    )
    llm_kwargs: dict[str, Any] | None = Field(
        default=None,
        description="Extra LLM constructor kwargs.",
    )
    llm_call_kwargs: dict[str, Any] | None = Field(
        default=None,
        description="Extra LLM call kwargs (e.g. extra_body).",
    )
    session_id_headers: list[str] | None = Field(
        default=None,
        description="HTTP headers that receive the session ID.",
    )


class Terminus2(BaseAgent):
    MODEL_CONNECTION = ModelConnectionSpec(
        base_url_destination_names={"default": None},
        base_url_overrides=LITELLM_BASE_URL_OVERRIDES,
        default_api_format_by_provider={
            "gemini": ModelApiFormat.GOOGLE_GENERATE_CONTENT,
            "amazon-bedrock": ModelApiFormat.BEDROCK_CONVERSE,
        },
        agent_provider_access=ProviderAccess(
            api_key_candidate_names=["OPENAI_API_KEY", "ANTHROPIC_API_KEY"],
            base_url_candidate_names=["OPENAI_BASE_URL", "OPENAI_API_BASE"],
        ),
        supported_api_formats=[
            ModelApiFormat.OPENAI_CHAT_COMPLETIONS,
            ModelApiFormat.OPENAI_RESPONSES,
            ModelApiFormat.ANTHROPIC_MESSAGES,
        ],
    )
    capabilities = AgentCapabilities(
        base_url=True,
        reasoning_effort=True,
        atif=True,
        skills=True,
        mcp_servers=True,
    )

    options_model = Terminus2Options
    options: Terminus2Options

    @classmethod
    @override
    def check_model_credentials(cls, connection, *, kwargs, env, explicit_env=None):
        require_api_key_for_default_endpoint(connection, cls.name())

    @classmethod
    @override
    def resolve_model_connection_config(
        cls, model_name, resolve_env, **connection_kwargs
    ):
        native_options = connection_kwargs.get("kwargs") or {}
        backend = native_options.get("llm_backend", "litellm")
        if backend != "litellm" and any(
            connection_kwargs.get(name) is not None
            for name in ("base_url", "model_api_key_name", "model_api_format")
        ):
            raise ValueError(
                "Terminus model connection overrides require llm_backend=litellm"
            )
        if backend == LLMBackend.TINKER:
            return ResolvedModelConnection()
        native_url = native_options.get("api_base")
        if connection_kwargs.get("model_api_format") is None and native_options.get(
            "use_responses_api"
        ):
            connection_kwargs["model_api_format"] = ModelApiFormat.OPENAI_RESPONSES
        native_key = (native_options.get("llm_kwargs") or {}).get("api_key")
        connection_kwargs["model_api_key_from_kwargs"] = native_key
        connection_kwargs["base_url_from_kwargs"] = native_url or None
        access = super().resolve_model_connection_config(
            model_name, resolve_env, **connection_kwargs
        )
        return access

    def _init_llm(
        self,
        llm_backend: LLMBackend | str,
        model_name: str,
        temperature: float | None,
        collect_rollout_details: bool,
        llm_kwargs: dict[str, Any] | None,
        # LiteLLM-specific args
        api_base: str | None,
        session_id: str | None,
        max_thinking_tokens: int | None,
        reasoning_effort: str | None,
        model_info: dict[str, Any] | None,
        use_responses_api: bool,
    ) -> BaseLLM:
        """Initialize the LLM backend based on llm_backend parameter.

        Args:
            llm_backend: The LLM backend to use.
            model_name: Name of the model.
            temperature: Sampling temperature, if explicitly configured.
            collect_rollout_details: Whether to collect token IDs and logprobs.
            llm_kwargs: Additional kwargs passed to the LLM constructor.
            api_base: Base URL for LiteLLM API endpoint.
            session_id: Session ID for LiteLLM.
            max_thinking_tokens: Max thinking tokens for LiteLLM extended thinking.
            reasoning_effort: Reasoning effort level for LiteLLM.
            model_info: Model info dict for LiteLLM custom models.
            use_responses_api: Whether to use the Responses API.

        Returns:
            An initialized LLM instance.

        Raises:
            ValueError: If llm_backend is not a recognized backend.
        """
        # Normalize enum to string value for matching
        backend_value = (
            llm_backend.value if isinstance(llm_backend, LLMBackend) else llm_backend
        )
        constructor_kwargs = dict(llm_kwargs or {})
        if temperature is not None:
            constructor_kwargs["temperature"] = temperature

        match backend_value:
            case LLMBackend.LITELLM.value:
                litellm_debug = constructor_kwargs.pop("litellm_debug", False)
                configure_litellm_debug(debug=litellm_debug)

                return LiteLLM(
                    model_name=model_name,
                    api_base=api_base,
                    collect_rollout_details=collect_rollout_details,
                    session_id=session_id,
                    max_thinking_tokens=max_thinking_tokens,
                    reasoning_effort=reasoning_effort,
                    model_info=model_info,
                    use_responses_api=use_responses_api,
                    **constructor_kwargs,
                )
            case LLMBackend.TINKER.value:
                from harbor.llms.tinker import TinkerLLM

                return TinkerLLM(
                    model_name=model_name,
                    collect_rollout_details=collect_rollout_details,
                    **constructor_kwargs,
                )
            case _:
                raise ValueError(
                    f"Unknown llm_backend: {llm_backend!r}. "
                    f"Supported backends: {[b.value for b in LLMBackend]}"
                )

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        max_turns: int | None = None,
        parser_name: str = "json",
        api_base: str | None = None,
        temperature: float | None = None,
        reasoning_effort: Literal[
            "none", "minimal", "low", "medium", "high", "xhigh", "max", "default"
        ]
        | None = None,
        collect_rollout_details: bool = False,
        session_id: str | None = None,
        session_id_headers: list[str] | None = None,
        enable_summarize: bool = True,
        proactive_summarization_threshold: int = 8000,
        max_thinking_tokens: int | None = None,
        model_info: dict[str, Any] | None = None,
        trajectory_config: TrajectoryConfig | None = None,
        tmux_pane_width: int = 160,
        tmux_pane_height: int = 40,
        store_all_messages: bool = False,
        record_terminal_session: bool = True,
        interleaved_thinking: bool = False,
        suppress_max_turns_warning: bool = False,
        use_responses_api: bool = False,
        llm_backend: LLMBackend | str = LLMBackend.LITELLM,
        llm_kwargs: dict[str, Any] | None = None,
        llm_call_kwargs: dict[str, Any] | None = None,
        extra_env: dict[str, str] | None = None,
        *args,
        **kwargs,
    ):
        """Initialize Terminus 2 agent.

        Args:
            logs_dir: Directory to store logs
            model_name: Name of the model to use
            max_episodes: Maximum number of episodes (default: 1000000)
            parser_name: Parser to use - "json" or "xml" (default: "json")
            api_base: Base URL for the API endpoint
            temperature: Optional sampling temperature. If unset, no temperature is
                passed to the LLM backend. (default: None)
            reasoning_effort: Qualitative or quantitative measure of effort (default: None)
            collect_rollout_details: Whether to collect detailed rollout data including token IDs.
                NOTE: Rollout details will be incomplete if context summarization occurs.
                See class docstring for details. (default: False)
            session_id: Session ID for the agent (default: None)
            session_id_headers: HTTP headers that receive the session ID. For Modal
                Server sticky routing, use ``["Modal-Session-ID"]``. (default: None)
            enable_summarize: Whether to enable context summarization (default: True)
            proactive_summarization_threshold: Number of free tokens below which to trigger
                proactive summarization. Set to 0 to disable proactive summarization. (default: 8000)
            max_thinking_tokens: Maximum thinking tokens for Anthropic extended thinking mode.
                Minimum value is 1024. (default: None)
            model_info: Optional dict containing model information for custom models.
                Used to register the model with litellm. Common fields include:
                - max_input_tokens: Maximum input tokens (context length)
                - max_output_tokens: Maximum output tokens
                - input_cost_per_token: Cost per input token (optional)
                - output_cost_per_token: Cost per output token (optional)
                (default: None)
            trajectory_config: Optional TrajectoryConfig containing trajectory-related configurations.
                Available options:
                - raw_content (bool): If True, dump raw LLM responses into trajectory without
                  parsing into tool_calls. Useful for SFT data export. (default: False)
                - linear_history (bool): If True, split trajectory into separate files when context
                  summarization occurs, ensuring each trajectory represents a continuous linear
                  history sent to the LLM. When False, keep all steps from the main agent
                  in a single trajectory file despite chat history resets. (default: False)
                (default: None)
            tmux_pane_width: Starting tmux pane width (maps to `tmux -x`, default: 160)
            tmux_pane_height: Starting tmux pane height (maps to `tmux -y`, default: 40)
            record_terminal_session: Whether to capture terminal recordings via asciinema.
                (default: True)
            interleaved_thinking: Whether to include reasoning content in chat history
                and send to litellm in next round's conversation (default: False)
            suppress_max_turns_warning: Whether to suppress the warning about artificially
                limiting max_turns (default: False)
            llm_backend: LLM backend to use. Use LLMBackend.LITELLM or "litellm".
                (default: LLMBackend.LITELLM)
            llm_kwargs: Additional kwargs to pass to the LLM constructor.
                ``litellm_debug`` (bool): When True, re-enables litellm's verbose
                debug output (e.g. Provider List on unknown models). Suppressed by
                default. (default: False)
                (default: None)
            llm_call_kwargs: Extra kwargs to forward to LLM calls (e.g., extra_body).
            **kwargs: Additional arguments
        """
        leftover = dict(kwargs)
        episodes_from_kwargs = leftover.pop("episodes", None)
        max_episodes_from_kwargs = leftover.pop("max_episodes", None)
        super().__init__(
            logs_dir,
            model_name,
            *args,
            extra_env=extra_env,
            max_turns=max_turns,
            parser_name=parser_name,
            api_base=api_base,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            collect_rollout_details=collect_rollout_details,
            session_id=session_id,
            enable_summarize=enable_summarize,
            proactive_summarization_threshold=proactive_summarization_threshold,
            max_thinking_tokens=max_thinking_tokens,
            model_info=model_info,
            trajectory_config=trajectory_config,
            tmux_pane_width=tmux_pane_width,
            tmux_pane_height=tmux_pane_height,
            store_all_messages=store_all_messages,
            record_terminal_session=record_terminal_session,
            interleaved_thinking=interleaved_thinking,
            suppress_max_turns_warning=suppress_max_turns_warning,
            use_responses_api=use_responses_api,
            llm_backend=llm_backend,
            llm_kwargs=llm_kwargs,
            llm_call_kwargs=llm_call_kwargs,
            session_id_headers=session_id_headers,
            **leftover,
        )

        if model_name is None:
            raise ValueError("model_name is required for Terminus 2")

        self._model_name = model_name
        self._last_response_model_name: str | None = None
        resolved_model_info = self._resolve_model_info(
            model_name, self.options.model_info
        )

        self._llm = self._init_llm(
            llm_backend=self.options.llm_backend,
            model_name=model_name,
            temperature=self.options.temperature,
            collect_rollout_details=self.options.collect_rollout_details,
            llm_kwargs={
                **(self.options.llm_kwargs or {}),
                **(
                    {
                        "model_api_format": self._model_api_format,
                        "skip_model_parsing": self.skip_model_parsing,
                    }
                    if self._model_api_format
                    else {}
                ),
                **litellm_credential_kwargs(
                    self.model_connection,
                    explicit_env=self._extra_env,
                    model_kwargs=self.options.llm_kwargs,
                ),
            },
            api_base=litellm_api_base(
                self.model_connection, model_api_format=self._model_api_format
            ),
            session_id=self.options.session_id,
            max_thinking_tokens=self.options.max_thinking_tokens,
            reasoning_effort=self.options.reasoning_effort,
            model_info=resolved_model_info,
            use_responses_api=(
                self.model_connection.model_api_format
                == ModelApiFormat.OPENAI_RESPONSES
                or (self._model_api_format is None and self.options.use_responses_api)
            ),
        )
        self._parser = self._get_parser()
        self._prompt_template = self._get_prompt_template_path().read_text()
        self._timeout_template = self._get_timeout_template_path().read_text()

        # Contract check: the prompt template is the ONLY channel through which the
        # task instruction and the initial terminal state reach the model. Python's
        # str.format() silently drops unused kwargs, so a missing placeholder does not
        # raise -- the agent just runs blind. Fail loudly instead.
        for _ph in ("{instruction}", "{terminal_state}"):
            if _ph not in self._prompt_template:
                raise ValueError(
                    f"Prompt template {self._get_prompt_template_path().name} is missing "
                    f"the {_ph} placeholder; the agent would receive no task."
                )

        # Handle deprecated 'episodes' kwarg
        if episodes_from_kwargs is not None:
            self.logger.warning(
                "The 'episodes' parameter is deprecated and will be removed in a future version. "
                "Please use 'max_turns' instead."
            )

        # Determine the final max episodes value with proper precedence:
        # 1. max_turns (new parameter)
        # 2. max_episodes (deprecated but still supported)
        # 3. episodes from kwargs (deprecated)
        # 4. Default value of 1000000
        final_max_episodes = None
        if self.options.max_turns is not None:
            final_max_episodes = self.options.max_turns
        elif max_episodes_from_kwargs is not None:
            final_max_episodes = max_episodes_from_kwargs
        elif episodes_from_kwargs is not None:
            final_max_episodes = episodes_from_kwargs

        if final_max_episodes is not None:
            if not self.options.suppress_max_turns_warning:
                self.logger.warning(
                    f"max_turns (f.k.a. max_episodes) artificially limited to {final_max_episodes}. "
                    "Consider removing this limit for better task completion."
                )
            self._max_episodes = final_max_episodes
        else:
            self._max_episodes = 1000000
        self._chat: Chat | None = None
        self._context: AgentContext | None = None
        self._pending_completion = False
        self._session: TmuxSession | None = None
        self._api_request_times: list[float] = []
        self._n_episodes: int = 0
        self._session_id_headers = validate_session_id_headers(
            self.options.session_id_headers
        )
        self._session_id = (
            self.options.session_id if self.options.session_id else str(uuid.uuid4())
        )
        self._trajectory_steps: list[Step] = []
        self._llm_call_kwargs = copy.deepcopy(self.options.llm_call_kwargs or {})

        self._summarization_count: int = (
            0  # Track number of summarization subagents created
        )
        self._pending_subagent_refs: list[SubagentTrajectoryRef] | None = (
            None  # Track subagent refs to include in next step
        )
        self._pending_handoff_prompt: str | None = (
            None  # Track handoff prompt to include as user step
        )
        self._subagent_metrics = SubagentMetrics()  # Track subagent metrics separately
        self._subagent_rollout_details: list[
            RolloutDetail
        ] = []  # Track rollout details for each subagent

    def _resolve_model_info(
        self, model_name: str | None, provided_model_info: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if provided_model_info:
            return provided_model_info
        if model_name and "hosted_vllm" in model_name:
            self.logger.warning(
                "Model info is required when using hosted_vllm models. "
                "Please set `model_info` in your Terminus 2 configuration with "
                "`max_input_tokens`, `max_output_tokens`, and cost fields. "
                "Falling back to LiteLLM defaults, which may cause context or pricing issues."
            )
        return None

    @staticmethod
    @override
    def name() -> str:
        return AgentName.TERMINUS_2.value

    @override
    def version(self) -> str | None:
        return "2.0.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        if self.options.record_terminal_session:
            local_recording_path = environment.trial_paths.agent_dir / "recording.cast"
            remote_recording_path = EnvironmentPaths.agent_dir / "recording.cast"
        else:
            local_recording_path = None
            remote_recording_path = None

        self._session = TmuxSession(
            session_name=self.name(),
            environment=environment,
            logging_path=EnvironmentPaths.agent_dir / "terminus_2.pane",
            local_asciinema_recording_path=local_recording_path,
            remote_asciinema_recording_path=remote_recording_path,
            pane_width=self.options.tmux_pane_width,
            pane_height=self.options.tmux_pane_height,
            extra_env=self._extra_env,
            user=environment.default_user,
        )
        await self._session.start()

    def _get_parser(self):
        """Return the appropriate parser instance for this format."""
        if self.options.parser_name == "json":
            return TerminusJSONPlainParser()
        elif self.options.parser_name == "xml":
            return TerminusXMLPlainParser()
        else:
            raise ValueError(
                f"Unknown parser_name: {self.options.parser_name}. Use 'json' or 'xml'."
            )

    def _get_prompt_template_path(self) -> Path:
        """Return the path to the prompt template for this format."""
        if self.options.parser_name == "json":
            fname = (
                "terminus-json-plain-task.txt"
                if getattr(self.options, "task_mode", False)
                else "terminus-json-plain.txt"
            )
            return Path(__file__).parent / "templates" / fname
        elif self.options.parser_name == "xml":
            return Path(__file__).parent / "templates" / "terminus-xml-plain.txt"
        else:
            raise ValueError(
                f"Unknown parser_name: {self.options.parser_name}. Use 'json' or 'xml'."
            )

    def _get_timeout_template_path(self) -> Path:
        """Return the path to the timeout template for this format."""
        return Path(__file__).parent / "templates" / "timeout.txt"

    @staticmethod
    def _parse_skill_frontmatter(content: str) -> dict[str, str] | None:
        """Parse YAML frontmatter from SKILL.md content, returning name and description."""
        import re

        import yaml

        match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
        if not match:
            return None
        try:
            fm = yaml.safe_load(match.group(1))
        except yaml.YAMLError:
            return None
        if not isinstance(fm, dict) or "name" not in fm or "description" not in fm:
            return None
        return {"name": fm["name"], "description": fm["description"]}

    async def _build_skills_section(self, environment: BaseEnvironment) -> str | None:
        """Discover Agent Skills in skills_dir and return an <available_skills> XML block.

        Follows the Agent Skills spec: scans for subdirectories containing SKILL.md
        inside the remote environment, parses YAML frontmatter for name/description,
        and provides the absolute path so the model can ``cat`` the file to activate
        a skill.
        """
        if not self.skills_dir:
            return None

        if not await environment.is_dir(self.skills_dir):
            return None

        # List subdirectories containing SKILL.md in the remote environment
        result = await environment.exec(
            f"find {shlex.quote(self.skills_dir)} -mindepth 2 -maxdepth 2"
            " -name SKILL.md -type f | sort",
            timeout_sec=10,
        )

        if result.return_code != 0 or not result.stdout or not result.stdout.strip():
            return None

        skill_md_paths = result.stdout.strip().splitlines()
        entries: list[tuple[str, str, str]] = []  # (name, description, location)

        for skill_md_path in skill_md_paths:
            cat_result = await environment.exec(
                f"cat {shlex.quote(skill_md_path)}", timeout_sec=10
            )
            if cat_result.return_code != 0 or not cat_result.stdout:
                continue
            fm = self._parse_skill_frontmatter(cat_result.stdout)
            if fm is None:
                continue
            entries.append((fm["name"], fm["description"], skill_md_path))

        if not entries:
            return None

        from xml.etree.ElementTree import Element, SubElement, indent, tostring

        root = Element("available_skills")
        for name, description, location in entries:
            skill = SubElement(root, "skill")
            SubElement(skill, "name").text = name
            SubElement(skill, "description").text = description
            SubElement(skill, "location").text = location

        indent(root, space="  ")
        return "\n" + tostring(root, encoding="unicode")

    def _get_error_response_type(self) -> str:
        """Return the response type name for error messages.

        Examples: 'JSON response', 'response'
        """
        if self.options.parser_name == "json":
            return "JSON response"
        elif self.options.parser_name == "xml":
            return "response"
        else:
            raise ValueError(
                f"Unknown parser_name: {self.options.parser_name}. Use 'json' or 'xml'."
            )

    def _get_completion_confirmation_message(self, terminal_output: str) -> str:
        """Return the format-specific task completion confirmation message."""
        if self.options.parser_name == "json":
            return (
                f"Current terminal state:\n{terminal_output}\n\n"
                "Are you sure you want to mark the task as complete? "
                "This will trigger your solution to be graded and you won't be able to "
                'make any further corrections. If so, include "task_complete": true '
                "in your JSON response again."
            )
        elif self.options.parser_name == "xml":
            return (
                f"Current terminal state:\n{terminal_output}\n\n"
                "Are you sure you want to mark the task as complete? "
                "This will trigger your solution to be graded and you won't be able to "
                "make any further corrections. If so, include "
                "<task_complete>true</task_complete> again."
            )
        else:
            raise ValueError(
                f"Unknown parser_name: {self.options.parser_name}. Use 'json' or 'xml'."
            )

    def _count_total_tokens(self, chat: Chat) -> int:
        """Count total tokens across all messages in the chat."""
        from litellm.utils import token_counter

        return token_counter(model=self._model_name, messages=chat.messages)

    def _limit_output_length(self, output: str, max_bytes: int = 10000) -> str:
        """
        Limit output to specified byte length, keeping first and last portions.

        Args:
            output: The terminal output to potentially truncate
            max_bytes: Maximum allowed bytes (default 10000)

        Returns:
            str: Original output if under limit, or truncated with middle omitted
        """
        if len(output.encode("utf-8")) <= max_bytes:
            return output

        # Calculate portions (half each for first and last)
        portion_size = max_bytes // 2

        # Convert to bytes for accurate splitting
        output_bytes = output.encode("utf-8")

        # Get first portion
        first_portion = output_bytes[:portion_size].decode("utf-8", errors="ignore")

        # Get last portion
        last_portion = output_bytes[-portion_size:].decode("utf-8", errors="ignore")

        # Calculate omitted bytes
        omitted_bytes = (
            len(output_bytes)
            - len(first_portion.encode("utf-8"))
            - len(last_portion.encode("utf-8"))
        )

        return (
            f"{first_portion}\n[... output limited to {max_bytes} bytes; "
            f"{omitted_bytes} interior bytes omitted ...]\n{last_portion}"
        )

    # Lines that carry no decision-relevant information once the previous
    # observation has been read: package-manager chatter and progress bars.
    _NOISE_PREFIXES = (
        "Get:", "Ign:", "Hit:", "Unpacking ", "Selecting previously ",
        "Preparing to unpack ", "Setting up ", "Reading database ",
        "Processing triggers ", "Collecting ", "Downloading ",
        "Requirement already satisfied", "Building wheel ", "Created wheel ",
        "Stored in directory ", "Successfully built ", "Successfully installed ",
    )
    _NOISE_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)?%\s*[\[|=]|\[[#=>.\s-]{6,}\])")
    _ERROR_LINE_RE = re.compile(
        r"(?i)\b(error|failed|failure|traceback|exception|assert|fatal|"
        r"segmentation fault|undefined reference|no such file|not found)\b"
    )

    def _is_noise_line(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return False
        if stripped.startswith(self._NOISE_PREFIXES):
            return True
        return bool(self._NOISE_RE.match(stripped))

    def _slim_text(self, text: str, previous: str) -> str:
        """Drop lines the model already saw and progress chatter.

        The previous observation is still in the chat history, so repeating it
        buys nothing. The last `obs_keep_last_lines` lines are always kept: a
        trailing prompt or counter may change meaning even when it looks
        identical to the previous step.
        """
        if not previous:
            return text
        seen = {line.strip() for line in previous.splitlines() if line.strip()}
        lines = text.splitlines()
        keep_last = max(0, int(self.options.obs_keep_last_lines))
        tail_start = max(0, len(lines) - keep_last)
        out: list[str] = []
        for index, line in enumerate(lines):
            if index >= tail_start:
                out.append(line)
                continue
            stripped = line.strip()
            if not stripped:
                out.append("")
            elif stripped in seen or self._is_noise_line(stripped):
                continue
            else:
                out.append(line)
        return "\n".join(out)

    @staticmethod
    def _take_head_lines(text: str, budget: int) -> str:
        if budget <= 0:
            return ""
        used = 0
        kept: list[str] = []
        for line in text.splitlines():
            size = len(line.encode("utf-8")) + 1
            if used + size > budget:
                break
            kept.append(line)
            used += size
        return "\n".join(kept)

    @staticmethod
    def _take_tail_lines(text: str, budget: int) -> str:
        if budget <= 0:
            return ""
        used = 0
        kept: list[str] = []
        for line in reversed(text.splitlines()):
            size = len(line.encode("utf-8")) + 1
            if used + size > budget:
                break
            kept.append(line)
            used += size
        kept.reverse()
        return "\n".join(kept)

    def _select_output(self, text: str, max_bytes: int) -> str:
        """Spend `max_bytes` on error lines first, then head and tail.

        Stock keeps head+tail halves, so an error printed in the middle of a
        long log is exactly what gets cut. Errors are the only lines the next
        decision depends on, so they get a fixed reserve.
        """
        if len(text.encode("utf-8")) <= max_bytes:
            return text
        error_lines: list[str] = []
        seen: set[str] = set()
        for line in text.splitlines():
            if self._ERROR_LINE_RE.search(line) and line not in seen:
                seen.add(line)
                error_lines.append(line)
        error_text = "\n".join(error_lines)
        error_budget = min(4096, max_bytes // 2)
        error_text = self._take_head_lines(error_text, error_budget)
        used = len(error_text.encode("utf-8"))
        head_budget = min(1024, (max_bytes - used) // 3)
        head_text = self._take_head_lines(text, head_budget)
        used += len(head_text.encode("utf-8"))
        tail_text = self._take_tail_lines(text, max(0, max_bytes - used))
        parts = []
        if error_text:
            parts.append("[error lines]\n" + error_text)
        if head_text:
            parts.append("[head]\n" + head_text)
        if tail_text:
            parts.append("[tail]\n" + tail_text)
        parts.append(
            "[output limited to %d bytes; full text omitted]" % max_bytes
        )
        return "\n".join(parts)

    def _has_novel_line(self, text: str, previous: str) -> bool:
        """True if *text* carries any line the previous observation did not.

        Noise lines do not count: a progress bar that advanced by one percent
        is not new information. This is what lets an unchanged screen collapse
        to one marker line instead of a 40-line redraw.
        """
        if not previous:
            return True
        seen = {line.strip() for line in previous.splitlines() if line.strip()}
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped in seen:
                continue
            if self._is_noise_line(stripped):
                continue
            return True
        return False

    def _render_observation(self, text: str) -> str:
        """Build the observation inserted into the chat for this step.

        `obs_slim_mode` off keeps stock behaviour byte-for-byte. On, the
        observation is reduced at insertion time only — the already-cached
        prompt prefix is never rewritten, so cache hit rate is unaffected.
        """
        if not bool(getattr(self.options, "obs_slim_mode", False)):
            return self._limit_output_length(text)
        previous = getattr(self, "_previous_observation", None) or ""
        last = next(
            (line for line in reversed(text.splitlines()) if line.strip()), ""
        )
        marker = "[no change since previous step]"
        if not self._has_novel_line(text, previous):
            self._previous_observation = text
            return f"{marker} last: {last[:120]}" if last else marker
        slimmed = self._slim_text(text, previous)
        self._previous_observation = text
        if not slimmed.strip():
            return f"{marker} last: {last[:120]}" if last else marker
        return self._select_output(
            slimmed, int(self.options.obs_budget_bytes)
        )

    def _unwind_messages_to_free_tokens(
        self, chat: Chat, target_free_tokens: int = 4000
    ) -> None:
        """Remove recent messages until we have enough free tokens."""
        context_limit = self._llm.get_model_context_limit()

        while len(chat.messages) > 1:  # Keep at least the first message
            current_tokens = self._count_total_tokens(chat)
            free_tokens = context_limit - current_tokens

            if free_tokens >= target_free_tokens:
                break

            # Remove the most recent pair of messages (user + assistant)
            if len(chat.messages) >= 2:
                chat._messages = chat.messages[:-2]
            else:
                break

        chat.reset_response_chain()
        free_tokens = context_limit - self._count_total_tokens(chat)
        self.logger.debug(
            f"Unwound messages. Remaining messages: {len(chat.messages)}, "
            f"Free tokens: approximately {free_tokens}"
        )

    def _collect_subagent_rollout_detail(self, response: LLMResponse) -> None:
        """Collect rollout details from a subagent LLM response.

        Args:
            response: The LLM response containing token IDs and logprobs
        """
        if not self.options.collect_rollout_details:
            return

        rollout_detail: RolloutDetail = {}
        if response.prompt_token_ids is not None:
            rollout_detail["prompt_token_ids"] = [response.prompt_token_ids]
        if response.completion_token_ids is not None:
            rollout_detail["completion_token_ids"] = [response.completion_token_ids]
        if response.logprobs is not None:
            rollout_detail["logprobs"] = [response.logprobs]
        if response.extra is not None:
            rollout_detail["extra"] = {
                key: [value] for key, value in response.extra.items()
            }

        if rollout_detail:
            self._subagent_rollout_details.append(rollout_detail)

    def _update_subagent_metrics(self, usage_info) -> None:
        """Update subagent metrics with usage information from an LLM response.

        Args:
            usage_info: Usage information from LLM response containing token counts and cost
        """
        if not usage_info:
            return

        self._subagent_metrics.total_prompt_tokens += usage_info.prompt_tokens
        self._subagent_metrics.total_completion_tokens += usage_info.completion_tokens
        self._subagent_metrics.total_cached_tokens += usage_info.cache_tokens
        self._subagent_metrics.total_cost_usd += usage_info.cost_usd

    def _extract_usage_metrics(self, usage_info) -> tuple[int, int, int, float]:
        """Extract and normalize metrics from usage info.

        Args:
            usage_info: Usage information from LLM response

        Returns:
            Tuple of (prompt_tokens, completion_tokens, cached_tokens, cost_usd)
        """
        if not usage_info:
            return 0, 0, 0, 0

        return (
            usage_info.prompt_tokens,
            usage_info.completion_tokens,
            usage_info.cache_tokens,
            usage_info.cost_usd if usage_info.cost_usd > 0 else 0,
        )

    def _track_api_request_time(self, start_time: float) -> None:
        """Track API request time from start timestamp.

        Args:
            start_time: Start time from time.time()
        """
        end_time = time.time()
        request_time_ms = (end_time - start_time) * 1000
        self._api_request_times.append(request_time_ms)

    async def _run_subagent(
        self,
        prompt: str,
        message_history: list[dict[str, Any]],
        steps: list[Step],
        session_id: str,
        agent_name: str,
        filename_suffix: str,
        summary_text: str,
        subagent_name_for_logging: str = "subagent",
    ) -> tuple[LLMResponse, SubagentTrajectoryRef]:
        """Run a subagent and return its response and trajectory reference.

        This helper encapsulates the common pattern of:
        1. Appending the prompt step to the trajectory
        2. Calling the LLM with the prompt and message history
        3. Tracking API request time
        4. Updating subagent metrics
        5. Appending the response step to the trajectory
        6. Collecting rollout details
        7. Saving the subagent trajectory

        Args:
            prompt: The prompt to send to the LLM
            message_history: The message history to provide context
            steps: The trajectory steps (will be modified to include prompt and response steps)
            session_id: Session ID for the subagent
            agent_name: Name of the subagent (e.g., "terminus-2-summarization-summary")
            filename_suffix: Suffix for trajectory filename (e.g., "summary", "questions", "answers")
            summary_text: Human-readable summary for the trajectory ref
            subagent_name_for_logging: Name used in logging messages

        Returns:
            tuple: (LLM response, SubagentTrajectoryRef)
        """
        # Append the prompt step
        prompt_step_id = len(steps) + 1
        steps.append(
            Step(
                step_id=prompt_step_id,
                timestamp=datetime.now(timezone.utc).isoformat(),
                source="user",
                message=prompt,
            )
        )
        response_step_id = prompt_step_id + 1

        start_time = time.time()
        response: LLMResponse = await self._llm.call(
            prompt=prompt,
            message_history=message_history,
            **self._llm_call_kwargs,
        )
        self._track_api_request_time(start_time)

        usage_info = response.usage
        self._update_subagent_metrics(usage_info)

        self._append_subagent_response_step(
            steps,
            response_step_id,
            response,
            usage_info,
            subagent_name_for_logging,
        )

        self._collect_subagent_rollout_detail(response)

        trajectory_ref = self._save_subagent_trajectory(
            session_id=session_id,
            agent_name=agent_name,
            steps=steps,
            usage_info=usage_info,
            filename_suffix=filename_suffix,
            summary_text=summary_text,
        )

        return response, trajectory_ref

    async def _summarize(
        self, chat: Chat, original_instruction: str, session: TmuxSession
    ) -> tuple[str, list[SubagentTrajectoryRef] | None]:
        """Create a summary of the agent's work to pass to a new agent instance.

        This method implements a three-step context summarization process using separate
        subagents to compress conversation history while preserving critical information:

        **Step 1: Summary Generation (SUBAGENT 1)**
        - Message history: Unwound chat.messages (limited context after token freeing)
        - Prompt: Generate comprehensive summary of all work completed so far
        - Response: summary_response.content (detailed narrative of progress)

        **Step 2: Question Asking (SUBAGENT 2)**
        - Message history: [] (fresh start, no conversation context)
        - Prompt: Given the original task, summary from Step 1, and current terminal screen,
        generate questions about information missing from the summary.
        - Response: model_questions (list of clarifying questions)

        **Step 3: Answer Providing (SUBAGENT 3)**
        - Message history: chat.messages + [summary_prompt, summary_response] (extended context)
        - Prompt: Given the questions from Step 2, answer the questions based on full conversation history.
        - Response: answers_response.content (detailed answers)

        **Final handoff:**
        - Chat history replaced with: [system, question_prompt (which includes summary from step 1), model_questions]
        - Result: Compressed context that preserves critical task-specific information, allowing
        the main agent to continue working on the task without losing context.

        **Why three steps?** This question-answer approach ensures the summarization doesn't
        lose important details - the questions subagent identifies gaps, and the answers
        subagent (with full context) fills them in.

        Args:
            chat: Chat object containing conversation history (may be unwound)
            original_instruction: The original task instruction from user
            session: TmuxSession for capturing current terminal state

        Returns:
            tuple: (handoff_prompt, subagent_trajectory_refs)
                - handoff_prompt: The prompt to continue with (includes answers + instructions)
                - subagent_trajectory_refs: List of 3 SubagentTrajectoryRef objects, or None if summarization failed
        """
        if len(chat.messages) == 0:
            return original_instruction, None

        # Increment summarization count
        self._summarization_count += 1
        subagent_trajectory_refs = []

        # ===== SUBAGENT 1: Summary Generation =====
        summary_session_id = (
            f"{self._session_id}-summarization-{self._summarization_count}-summary"
        )

        # Trajectory needs to reflect what is sent to LLM: essentially the previous chat
        # history, minus the messages that were removed to free up tokens.
        # Calculate how many trajectory steps to include based on remaining chat messages:
        # - Chat has: [system, agent1, user1, agent2, user2, ...]
        # - Trajectory has: [step1_system, step2_agent, step3_agent, ...]
        # - Formula: steps_to_include = 1 + (num_messages - 1) // 2
        steps_to_include = 1 + (len(chat.messages) - 1) // 2
        summary_steps, step_id_counter = self._prepare_copied_trajectory_steps(
            steps_to_include
        )

        summary_prompt = f"""You are about to hand off your work to another AI agent.
            Please provide a comprehensive summary of what you have
            accomplished so far on this task:

Original Task: {original_instruction}

Based on the conversation history, please provide a detailed summary covering:
1. **Major Actions Completed** - List each significant command you executed
            and what you learned from it.
2. **Important Information Learned** - A summary of crucial findings, file
            locations, configurations, error messages, or system state discovered.
3. **Challenging Problems Addressed** - Any significant issues you
            encountered and how you resolved them.
4. **Current Status** - Exactly where you are in the task completion process.


Be comprehensive and detailed. The next agent needs to understand everything
            that has happened so far in order to continue."""

        summary_response, summary_trajectory_ref = await self._run_subagent(
            prompt=summary_prompt,
            message_history=chat.messages,
            steps=summary_steps,
            session_id=summary_session_id,
            agent_name="terminus-2-summarization-summary",
            filename_suffix="summary",
            summary_text=f"Context summarization {self._summarization_count}: Step 1 - Summary generation",
            subagent_name_for_logging="summary generation LLM call",
        )
        subagent_trajectory_refs.append(summary_trajectory_ref)

        # ===== SUBAGENT 2: Question Asking =====
        current_screen = await session.capture_pane(capture_entire=False)
        questions_session_id = (
            f"{self._session_id}-summarization-{self._summarization_count}-questions"
        )
        questions_steps = []

        question_prompt = f"""You are picking up work from a previous AI agent on this task:

**Original Task:** {original_instruction}

**Summary from Previous Agent:**
{summary_response.content}

**Current Terminal Screen:**
{current_screen}

Please begin by asking several questions (at least five, more if necessary)
about the current state of the solution that are not answered in the summary
from the prior agent. After you ask these questions you will be on your own,
so ask everything you need to know."""

        questions_response, questions_trajectory_ref = await self._run_subagent(
            prompt=question_prompt,
            message_history=[],
            steps=questions_steps,
            session_id=questions_session_id,
            agent_name="terminus-2-summarization-questions",
            filename_suffix="questions",
            summary_text=f"Context summarization {self._summarization_count}: Step 2 - Question asking",
            subagent_name_for_logging="questions subagent",
        )
        model_questions = questions_response.content
        subagent_trajectory_refs.append(questions_trajectory_ref)

        # ===== SUBAGENT 3: Answer Providing =====
        answers_session_id = (
            f"{self._session_id}-summarization-{self._summarization_count}-answers"
        )

        # Reuse the actual trajectory steps (same as summary subagent)
        # At this point, chat.messages has the same unwound history as in summary subagent
        answers_steps, step_id_counter = self._prepare_copied_trajectory_steps(
            steps_to_include
        )

        # Add the summary prompt and response steps that are part of the message history
        # Mark these as copied context since they were already part of the summary subagent trajectory
        answers_steps.append(
            Step(
                step_id=step_id_counter,
                timestamp=datetime.now(timezone.utc).isoformat(),
                source="user",
                message=summary_prompt,
                is_copied_context=True,
            )
        )
        step_id_counter += 1

        answers_steps.append(
            Step(
                step_id=step_id_counter,
                timestamp=datetime.now(timezone.utc).isoformat(),
                source="agent",
                model_name=summary_response.model_name or self._model_name,
                message=summary_response.content,
                reasoning_content=summary_response.reasoning_content,
                is_copied_context=True,
                extra={
                    "note": "Copied from summary subagent - metrics already recorded there"
                },
            )
        )
        step_id_counter += 1

        answer_request_prompt = (
            "The next agent has a few questions for you, please answer each of them one by one in detail:\n\n"
            + model_questions
        )

        # The answer subagent should see: unwound chat history + summary prompt + summary response
        answers_message_history = chat.messages + [
            {"role": "user", "content": summary_prompt},
            {"role": "assistant", "content": summary_response.content},
        ]

        answers_response, answers_trajectory_ref = await self._run_subagent(
            prompt=answer_request_prompt,
            message_history=answers_message_history,
            steps=answers_steps,
            session_id=answers_session_id,
            agent_name="terminus-2-summarization-answers",
            filename_suffix="answers",
            summary_text=f"Context summarization {self._summarization_count}: Step 3 - Answer providing",
            subagent_name_for_logging="answers subagent",
        )
        subagent_trajectory_refs.append(answers_trajectory_ref)

        # Update chat history with the handoff context
        # Note: We only include questions, not answers. The answers will be provided
        # via the handoff_prompt to the next agent iteration.
        chat._messages = [
            chat.messages[0],
            {"role": "user", "content": question_prompt},
            {"role": "assistant", "content": model_questions},
        ]
        chat.reset_response_chain()

        handoff_prompt = (
            "Here are the answers the other agent provided.\n\n"
            + answers_response.content
            + "\n\n"
            + "Continue working on this task from where the previous agent left off."
            " You can no longer ask questions. Please follow the spec to interact with "
            "the terminal."
        )

        return handoff_prompt, subagent_trajectory_refs

    async def _check_proactive_summarization(
        self, chat: Chat, original_instruction: str, session: TmuxSession
    ) -> tuple[str, list[SubagentTrajectoryRef] | None] | None:
        """Check if we should proactively summarize due to token usage.

        Returns:
            tuple: (summary_prompt, subagent_trajectory_ref) if summarization occurred, None otherwise
        """
        context_limit = self._llm.get_model_context_limit()
        current_tokens = self._count_total_tokens(chat)
        free_tokens = context_limit - current_tokens

        if free_tokens < self.options.proactive_summarization_threshold:
            self.logger.debug(
                f"Proactively summarizing. Free tokens: approximately {free_tokens}"
            )
            try:
                summary_prompt, subagent_trajectory_refs = await self._summarize(
                    chat, original_instruction, session
                )
                return (summary_prompt, subagent_trajectory_refs)
            except Exception as e:
                self.logger.error(f"Error in proactively summarizing: {e}")

        return None

    @retry(
        stop=stop_after_attempt(3),
        # Do not retry since it is only raised when summarization is OFF, and we will
        # likely hit the context length limit again despite retrying.
        retry=(
            retry_if_not_exception_type(ContextLengthExceededError)
            # To avoid asyncio.CancelledError retries which inherits from BaseException
            # rather than Exception
            & retry_if_exception_type(Exception)
        ),
        reraise=True,
    )
    async def _query_llm(
        self,
        chat: Chat,
        prompt: str,
        original_instruction: str = "",
        session: TmuxSession | None = None,
    ) -> LLMResponse:
        try:
            start_time = time.time()
            llm_response = await chat.chat(
                prompt,
                **self._llm_call_kwargs,
            )
            end_time = time.time()
            request_time_ms = (end_time - start_time) * 1000
            self._api_request_times.append(request_time_ms)

            return llm_response

        except ContextLengthExceededError:
            # First, we check whether we want to summarize or not
            if not self.options.enable_summarize:
                self.logger.debug("Context length exceeded and summarization is OFF.")
                raise

            self.logger.debug("Context length exceeded. Using fallback summarization.")

            if session is None:
                raise RuntimeError("Cannot handle context length error without session")

            self._unwind_messages_to_free_tokens(chat, target_free_tokens=4000)

            summary_prompt = None
            # Fallback 1: Try full summary
            try:
                self.logger.debug("SUMMARIZATION: Attempting full summary")
                summary_prompt, subagent_trajectory_refs = await self._summarize(
                    chat, original_instruction, session
                )
                # Store subagent_refs to include in the trajectory
                self._pending_subagent_refs = subagent_trajectory_refs
                # Store handoff prompt to add as a user step
                self._pending_handoff_prompt = summary_prompt
                self.logger.debug("SUMMARIZATION: Full summary succeeded")
            except Exception as e:
                self.logger.debug(f"SUMMARIZATION: Full summary failed: {e}")

            # Fallback 2: Try short summary
            if summary_prompt is None:
                try:
                    self.logger.debug("SUMMARIZATION: Attempting short summary")
                    current_screen = await session.capture_pane(capture_entire=False)
                    limited_screen = current_screen[-1000:] if current_screen else ""

                    short_prompt = f"Briefly continue this task: {original_instruction}\n\nCurrent state: {limited_screen}\n\nNext steps (2-3 sentences):"

                    short_llm_response: LLMResponse = await self._llm.call(
                        prompt=short_prompt,
                        **self._llm_call_kwargs,
                    )
                    summary_prompt = f"{original_instruction}\n\nSummary: {short_llm_response.content}"
                    self.logger.debug("SUMMARIZATION: Short summary succeeded")
                except Exception as e:
                    self.logger.error(f"SUMMARIZATION: Short summary failed: {e}")

            # Fallback 3: Ultimate fallback (no LLM calls)
            if summary_prompt is None:
                self.logger.debug("SUMMARIZATION: Using ultimate fallback")
                current_screen = await session.capture_pane(capture_entire=False)
                limited_screen = current_screen[-1000:] if current_screen else ""
                summary_prompt = (
                    f"{original_instruction}\n\nCurrent state: {limited_screen}"
                )

            try:
                start_time = time.time()
                llm_response = await chat.chat(
                    summary_prompt,
                    **self._llm_call_kwargs,
                )
                end_time = time.time()
                request_time_ms = (end_time - start_time) * 1000
                self._api_request_times.append(request_time_ms)

            except Exception as e:
                self.logger.error(f"Even fallback chat failed: {e}")
                llm_response = LLMResponse(
                    content="Technical difficulties. Please continue with the task."
                )

            return llm_response

        except OutputLengthExceededError as e:
            self.logger.debug(f"Output length exceeded: {e}")

            truncated_response = getattr(
                e, "truncated_response", "[TRUNCATED RESPONSE NOT AVAILABLE]"
            )

            # Try to salvage a valid response from the truncated output
            # Only available for XML parser
            salvaged_response = None
            has_multiple_blocks = False

            if hasattr(self._parser, "salvage_truncated_response"):
                salvaged_response, has_multiple_blocks = (
                    self._parser.salvage_truncated_response(truncated_response)
                )

            if salvaged_response:
                self.logger.debug(
                    "Output exceeded length but found valid response. "
                    "Using truncated version."
                )

                return salvaged_response

            # If we get here, we couldn't salvage a valid response
            # Try to parse the truncated response to get warnings
            warnings_text = ""
            try:
                parse_result = self._parser.parse_response(truncated_response)
                if parse_result.warning:
                    warnings_text = (
                        f"\n\nParser warnings from your truncated response:\n"
                        f"{parse_result.warning}"
                    )
            except Exception as parse_error:
                self.logger.debug(f"Failed to parse truncated response: {parse_error}")

            # Get the actual output limit for the model
            output_limit = self._llm.get_model_output_limit()
            if output_limit is not None:
                limit_str = f"{output_limit} tokens"
            else:
                limit_str = "the maximum output length"

            error_msg = (
                "ERROR!! NONE of the actions you just requested were performed "
                f"because you exceeded {limit_str}. "
                f"Your outputs must be less than {limit_str}. Re-issue this request, "
                f"breaking it into chunks each of which is less than {limit_str}."
            )

            if warnings_text:
                error_msg += warnings_text

            chat.messages.append({"role": "user", "content": prompt})
            chat.messages.append({"role": "assistant", "content": truncated_response})
            chat.reset_response_chain()

            return await self._query_llm(
                chat=chat,
                prompt=error_msg,
                original_instruction=original_instruction,
                session=session,
            )

        except Exception as e:
            self.logger.error(f"Unknown Error in LLM interaction: {e}")
            raise e

    async def _handle_llm_interaction(
        self,
        chat: Chat,
        prompt: str,
        original_instruction: str = "",
        session: TmuxSession | None = None,
    ) -> tuple[list[Command], bool, str, str, str, LLMResponse]:
        llm_response = await self._query_llm(
            chat, prompt, original_instruction, session
        )

        result = self._parser.parse_response(llm_response.content)

        feedback = ""
        if result.error:
            feedback += f"ERROR: {result.error}"
            if result.warning:
                feedback += f"\nWARNINGS: {result.warning}"
        elif result.warning:
            feedback += f"WARNINGS: {result.warning}"

        if result.warning:
            self.logger.debug(f"Parser warnings: {result.warning}")

        commands = []
        for parsed_cmd in result.commands:
            commands.append(
                Command(
                    keystrokes=parsed_cmd.keystrokes,
                    duration_sec=min(parsed_cmd.duration, 60),
                )
            )

        return (
            commands,
            result.is_task_complete,
            feedback,
            result.analysis,
            result.plan,
            llm_response,
        )

    _TASK_DIR = "/tmp/.evo_tasks"
    # A leading "^" is accepted because the model writes both spellings.
    _CONTROL_KEYS = frozenset(
        {"C-c", "C-z", "C-d", "C-\\", "C-C", "C-Z", "C-D", "^C", "^Z", "^D"}
    )
    # `root@95d6e5b42ccc:/app#` — the shell prompt is the only reliable signal
    # that a foreground command finished. A heredoc continuation (`> `) or a
    # confirmation prompt deliberately does not match, so the wait keeps going.
    _SHELL_PROMPT_RE = re.compile(r"^[^\s@]{1,32}@[^\s:]{1,64}:[^\n]{0,80}[#$]\s*$")
    # A *pure* environment command: nothing follows it.  Only these may run in
    # the tmux shell itself.  `cd X && make` must NOT match: the trailing work
    # would then run in the foreground and the whole waiting problem returns.
    _ENV_CMD_RE = re.compile(
        r"^\s*(?:(?:cd|export|source|\.|set|unset|alias|unalias|pushd|popd|ulimit|umask)\b"
        r"[^;&|\n]*)$"
    )
    # `cd /app && <work>` keeps its meaning when the cd runs in the shell and
    # the rest is submitted as a task: the task script inherits the shell cwd.
    _CD_PREFIX_RE = re.compile(
        r"^\s*((?:cd\s+(?:\"[^\"]+\"|'[^']+'|\S+)\s*(?:&&|;)\s*)+)(\S[\s\S]*)$"
    )

    def _task_mode(self) -> bool:
        return bool(getattr(self.options, "task_mode", False))

    def _is_env_command(self, cmd: str) -> bool:
        """Environment mutations must run in the tmux shell itself.

        Wrapping them in a detached subshell would leave the parent cwd and
        environment unchanged, and every later command would run in the wrong
        place.
        """
        return bool(self._ENV_CMD_RE.match(cmd))

    @classmethod
    def _split_cd_prefix(cls, cmd: str) -> tuple[str, str]:
        """Split `cd a && cd b && work` into ('cd a && cd b', 'work').

        Returns ('', cmd) when there is no leading cd chain.  Without this the
        7% of commands written as `cd <dir> && <long job>` would fall into the
        environment branch and block the terminal, which is exactly the waste
        task_mode exists to remove.
        """
        m = cls._CD_PREFIX_RE.match(cmd)
        if not m:
            return "", cmd
        prefix = re.sub(r"(?:&&|;)\s*$", "", m.group(1)).strip()
        rest = m.group(2)
        if not prefix or not rest.strip():
            return "", cmd
        return prefix, rest


    async def _render_log(self, env, log: str) -> tuple[str, str]:
        """Return (header note, body) for a finished task, stock-style.

        Stock termini keeps 10 kB split evenly between head and tail.  A
        tail-only window hid the first 90 lines of a 130-line file in the
        feal run and the agent had to re-read, so match the stock budget.
        """
        max_bytes = int(getattr(self.options, "task_obs_max_bytes", 10000))
        probe = await env.exec(f"wc -l -c < {log} 2>/dev/null")
        parts = (probe.stdout or "").split()
        lines = parts[0] if parts else "0"
        try:
            size = int(parts[1]) if len(parts) > 1 else 0
        except ValueError:
            size = 0
        if size <= max_bytes:
            body = (await env.exec(f"cat {log} 2>/dev/null")).stdout or ""
            return "%s lines (all output shown)" % lines, body
        half = max_bytes // 2
        head = (await env.exec(f"head -c {half} {log} 2>/dev/null")).stdout or ""
        tail = (await env.exec(f"tail -c {half} {log} 2>/dev/null")).stdout or ""
        body = (
            head
            + "\n[... %d bytes omitted; full log: %s ...]\n" % (size - max_bytes, log)
            + tail
        )
        return "%s lines, %d bytes (head+tail shown)" % (lines, size), body

    async def _wait_for_exit(
        self, env, ex: str, tag: str, budget: float | None = None
    ) -> tuple[bool, str, float, float]:
        """Wait for the task's exit file, bounded by a cap or a stall.

        Stock behaviour hands control back every `task_wait_sec` and doubles
        the next window; that cost one LLM turn per poll. `task_wait_adaptive`
        keeps the wait inside the harness and returns only when the task ends,
        when the log stops growing, or at the hard cap.

        Returns (finished, exit_code, seconds_waited, next_budget).
        """
        cap = float(getattr(self.options, "task_wait_max_sec", 240.0))
        if bool(getattr(self.options, "task_wait_adaptive", False)):
            return await self._wait_until_done(env, ex, tag)
        start = float(budget if budget is not None
                      else getattr(self.options, "task_wait_sec", 45.0))
        budget = max(1.0, min(start, cap))
        waited = 0.0
        while waited < budget:
            probe = await env.exec(f"cat {ex} 2>/dev/null")
            code = (probe.stdout or "").strip()
            if code:
                return True, code, waited, budget
            await asyncio.sleep(1.0)
            waited += 1.0
        return False, "", waited, min(cap, budget * 2)

    async def _wait_until_done(
        self, env, ex: str, tag: str
    ) -> tuple[bool, str, float, float]:
        """Poll the exit file every second; sample log growth every 5 s.

        Log growth is the only liveness signal a detached task offers: a
        quiet install step and a hung process look identical on the clock,
        so the stall window is deliberately generous (120 s).
        """
        cap = float(getattr(self.options, "task_wait_cap_sec", 300.0))
        stall = float(getattr(self.options, "task_wait_stall_sec", 120.0))
        log = f"{self._TASK_DIR}/{tag}.log"
        waited = 0.0
        quiet = 0.0
        last_size = -1
        while waited < cap:
            probe = await env.exec(f"cat {ex} 2>/dev/null")
            code = (probe.stdout or "").strip()
            if code:
                return True, code, waited, cap
            if int(waited) % 5 == 0:
                size = await env.exec(f"wc -c < {log} 2>/dev/null")
                try:
                    size = int((size.stdout or "-1").strip())
                except ValueError:
                    size = -1
                if size != last_size:
                    last_size = size
                    quiet = 0.0
                else:
                    quiet += 5.0
                    if quiet >= stall:
                        return False, "", waited, cap
            await asyncio.sleep(1.0)
            waited += 1.0
        return False, "", waited, cap

    async def _run_as_task(self, session, keystrokes: str) -> tuple[bool, str]:
        """Submit one command as a detached task and wait on its exit file.

        Returns (completed, rendered_output). Never touches the tmux session
        while waiting: polling goes through environment.exec.
        """
        env = session.environment
        cd_prefix, work = self._split_cd_prefix(keystrokes)
        if cd_prefix:
            # Persist the working directory in the tmux shell, then submit only
            # the work as a task.  The script inherits the shell's cwd.
            # send_keys does not append a newline for non-blocking sends, and a
            # dangling `&&` would leave the shell waiting for more input.
            await session.send_keys(cd_prefix + "\n", block=False, min_timeout_sec=0.4)
            keystrokes = work
        seq = getattr(self, "_task_seq", 0)
        self._task_seq = seq + 1
        tag = f"{seq}"
        log = f"{self._TASK_DIR}/{tag}.log"
        ex = f"{self._TASK_DIR}/{tag}.exit"
        pid = f"{self._TASK_DIR}/{tag}.pid"
        script = f"{self._TASK_DIR}/{tag}.sh"

        body = keystrokes if keystrokes.endswith("\n") else keystrokes + "\n"
        payload = base64.b64encode(body.encode("utf-8")).decode("ascii")
        # setsid gives the job its own process group so a later `kill -TERM`
        # on the negative pid reaches children (make -j4, pip subprocesses).
        launch = (
            f"mkdir -p {self._TASK_DIR}; rm -f {log} {ex} {pid}; "
            f"echo {payload} | base64 -d > {script}; "
            f"( setsid bash -c 'echo $$ > {pid}; exec bash {script}' "
            f"< /dev/null > {log} 2>&1; echo $? > {ex} ) & "
            f"echo __TASK_{tag}__\n"
        )
        await session.send_keys(launch, block=False, min_timeout_sec=0.3)

        finished, code, waited, next_budget = await self._wait_for_exit(env, ex, tag)
        if finished:
            note, body = await self._render_log(env, log)
            return True, f"[task {tag} finished] exit={code} {note}\n" + body

        lines = await env.exec(f"wc -l < {log} 2>/dev/null")
        total = (lines.stdout or "0").strip()
        tail = await env.exec(f"tail -n 8 {log} 2>/dev/null")
        self._pending_task = (log, ex, tag, next_budget)
        return False, (
            f"[task {tag} STILL RUNNING] waited {waited:.0f}s, {total} lines so far.\n"
            f"Send empty keystrokes to keep waiting, or inspect {log}.\n"
            + (tail.stdout or "")
        )

    async def _await_pending(self, session) -> tuple[bool, str]:
        """Empty keystrokes mean 'keep waiting' for the last submitted task."""
        pending = getattr(self, "_pending_task", None)
        if not pending:
            return False, "(no task running; you may send a command)"
        log, ex, tag, budget = pending
        env = session.environment
        finished, code, waited, next_budget = await self._wait_for_exit(
            env, ex, tag, budget
        )
        if finished:
            self._pending_task = None
            note, body = await self._render_log(env, log)
            return True, f"[task {tag} finished] exit={code} {note}\n" + body
        self._pending_task = (log, ex, tag, next_budget)
        lines = await env.exec(f"wc -l < {log} 2>/dev/null")
        tail = await env.exec(f"tail -n 8 {log} 2>/dev/null")
        return False, (
            f"[task {tag} STILL RUNNING] waited {waited:.0f}s, "
            f"{(lines.stdout or '0').strip()} lines so far.\n"
            + (tail.stdout or "")
        )

    def _is_control_key(self, keystrokes: str) -> bool:
        return (keystrokes or "").strip() in self._CONTROL_KEYS

    async def _kill_pending(self, session) -> str:
        """Terminate the pending task's process group.

        The launcher writes the pid; `kill -TERM -pid` reaches children too,
        which a `send-keys C-c` from outside the detached session cannot.
        """
        pending = getattr(self, "_pending_task", None)
        if not pending:
            return "(no running job to kill)"
        _, ex, tag, _ = pending
        env = session.environment
        probe = await env.exec(f"cat {self._TASK_DIR}/{tag}.pid 2>/dev/null")
        pid = (probe.stdout or "").strip()
        if pid.isdigit():
            await env.exec(
                f"kill -TERM -{pid} 2>/dev/null || kill -TERM {pid} 2>/dev/null"
            )
        await env.exec(f"echo 130 > {ex} 2>/dev/null")
        self._pending_task = None
        return f"[killed job {tag}]"

    async def _wait_for_tty_idle(
        self,
        session,
        stall: float | None = None,
        cap: float | None = None,
    ) -> tuple[bool, str]:
        """Wait for the terminal to settle instead of re-asking the model.

        An empty keystroke used to cost one full LLM turn per poll. Two exits:
        the shell prompt came back (command finished), or the screen has not
        moved for `stall`. capture_pane is read-only, so polling does not
        consume the incremental buffer.

        `stall` / `cap` default to the idle-wait settings; sync-wait passes its
        own so the two callers can be tuned independently.
        """
        if stall is None:
            stall = float(getattr(self.options, "idle_wait_stall_sec", 60.0))
        if cap is None:
            cap = float(getattr(self.options, "idle_wait_cap_sec", 300.0))
        before = await session.capture_pane()
        total = 0.0
        quiet = 0.0
        while total < cap:
            await asyncio.sleep(2.0)
            total += 2.0
            quiet += 2.0
            now = await session.capture_pane()
            if now != before:
                before = now
                quiet = 0.0
            if self._looks_idle(now):
                break
            if quiet >= stall:
                break
        return False, await session.get_incremental_output()

    def _looks_idle(self, screen: str) -> bool:
        """True when the last non-empty line is a shell prompt."""
        for line in reversed((screen or "").splitlines()):
            if line.strip():
                return bool(self._SHELL_PROMPT_RE.match(line.strip()))
        return False

    async def _execute_commands(
        self,
        commands: list[Command],
        session: TmuxSession,
    ) -> tuple[bool, str]:
        """Execute a batch of commands in the terminal.

        Args:
            commands: List of commands to execute
            session: TmuxSession instance

        Returns:
            Tuple of (timeout_occurred, terminal_output)
        """
        if self._task_mode():
            if (len(commands) == 1
                    and bool(getattr(self.options, "ctl_keys_kill", True))
                    and self._is_control_key(commands[0].keystrokes)):
                return False, await self._kill_pending(session)
            if len(commands) == 1 and not (commands[0].keystrokes or "").strip():
                return await self._await_pending(session)
            chunks: list[str] = []
            all_done = True
            env_echo: list[str] = []
            for command in commands:
                ks = command.keystrokes or ""
                if self._is_env_command(ks):
                    await session.send_keys(
                        ks, block=False, min_timeout_sec=max(0.2, command.duration_sec)
                    )
                    env_echo.append(ks.strip())
                    continue
                done, out = await self._run_as_task(session, ks)
                all_done = all_done and done
                chunks.append(out)
            if env_echo:
                chunks.append("[env] " + " | ".join(env_echo) + " (applied to the shell)")
            return (not all_done), "\n".join(chunks)

        if (len(commands) == 1
                and bool(getattr(self.options, "idle_wait_mode", False))
                and not (commands[0].keystrokes or "").strip()):
            return await self._wait_for_tty_idle(session)

        # Sync wait: one foreground command, wait for its prompt instead of
        # returning at the model's duration cap. Control keys and pure env
        # commands are excluded: they finish instantly and must not delay the
        # next decision.
        if (len(commands) == 1
                and bool(getattr(self.options, "sync_wait_mode", False))
                and not self._is_control_key(commands[0].keystrokes)
                and not self._is_env_command(commands[0].keystrokes)):
            await session.send_keys(
                commands[0].keystrokes,
                block=False,
                min_timeout_sec=float(
                    getattr(self.options, "sync_wait_min_sec", 1.0)
                ),
            )
            return await self._wait_for_tty_idle(
                session,
                stall=float(getattr(self.options, "sync_wait_stall_sec", 60.0)),
                cap=float(getattr(self.options, "sync_wait_cap_sec", 300.0)),
            )

        for command in commands:
            ks = command.keystrokes
            if (bool(getattr(self.options, "ctl_keys_kill", True))
                    and self._is_control_key(ks)):
                # A trailing newline turned `C-c` into a command name, so the
                # shell answered `C-c: command not found` instead of signalling.
                ks = ks.strip()
            try:
                await session.send_keys(
                    ks,
                    block=False,
                    min_timeout_sec=command.duration_sec,
                )
            except TimeoutError:
                return True, self._timeout_template.format(
                    timeout_sec=command.duration_sec,
                    command=command.keystrokes,
                    terminal_state=self._limit_output_length(
                        await session.get_incremental_output()
                    ),
                )

        text = await session.get_incremental_output()
        # Slim mode caps once at render time, so error-first selection can
        # still see the whole text. Stock behaviour stays byte-for-byte.
        if bool(getattr(self.options, "obs_slim_mode", False)):
            return False, text
        return False, self._limit_output_length(text)

    async def _run_agent_loop(
        self,
        initial_prompt: str,
        chat: Chat,
        original_instruction: str = "",
    ) -> None:
        if self._context is None:
            raise RuntimeError("Agent context is not set. This should never happen.")

        prompt = initial_prompt

        self._context.n_input_tokens = 0
        self._context.n_output_tokens = 0
        self._context.n_cache_tokens = 0
        self._context.cost_usd = None

        if self._session is None:
            raise RuntimeError("Session is not set. This should never happen.")

        # Step ID offset accounts for initial steps in the trajectory:
        # Step 1: system message (includes task instruction)
        # Steps 2+: agent episodes (starting from episode 0)

        for episode in range(self._max_episodes):
            self._n_episodes = episode + 1
            if not await self._session.is_session_alive():
                self.logger.debug("Session has ended, breaking out of agent loop")
                return


            if original_instruction and self.options.enable_summarize:
                proactive_summary_result = await self._check_proactive_summarization(
                    chat,
                    original_instruction,
                    self._session,
                )
                if proactive_summary_result:
                    prompt, subagent_refs = proactive_summary_result
                    # Store subagent_refs to add a system step later
                    self._pending_subagent_refs = subagent_refs
                    # Also store the handoff prompt to add as a user step
                    self._pending_handoff_prompt = prompt

            # Track token counts and cost before this step
            tokens_before_input = chat.total_input_tokens
            tokens_before_output = chat.total_output_tokens
            tokens_before_cache = chat.total_cache_tokens
            cost_before = chat.total_cost

            (
                commands,
                is_task_complete,
                feedback,
                analysis,
                plan,
                llm_response,
            ) = await self._handle_llm_interaction(
                chat, prompt, original_instruction, self._session
            )

            # If we have pending subagent refs, add a system step to record the delegation
            # This must happen before we build the agent step
            # We use len(self._trajectory_steps) + 1 as the step_id to ensure it's sequential
            if self._pending_subagent_refs:
                self._trajectory_steps.append(
                    Step(
                        step_id=len(self._trajectory_steps) + 1,
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        source="system",
                        message="Performed context summarization and handoff to continue task.",
                        observation=Observation(
                            results=[
                                ObservationResult(
                                    subagent_trajectory_ref=self._pending_subagent_refs
                                )
                            ]
                        ),
                        extra={
                            "context_management": {
                                "type": "compaction",
                                "boundary": "replace",
                            }
                        },
                    )
                )
                self._pending_subagent_refs = None

            # Handle handoff prompt based on linear_history mode
            if self._pending_handoff_prompt:
                # If linear_history mode is enabled, split trajectory immediately WITHOUT adding handoff step
                # The handoff step will be added to the continuation trajectory during the split
                if (self.options.trajectory_config or {}).get("linear_history", False):
                    self._split_trajectory_on_summarization(
                        self._pending_handoff_prompt
                    )
                else:
                    # For non-linear mode, add the handoff prompt as a user step
                    self._trajectory_steps.append(
                        Step(
                            step_id=len(self._trajectory_steps) + 1,
                            timestamp=datetime.now(timezone.utc).isoformat(),
                            source="user",
                            message=self._pending_handoff_prompt,
                        )
                    )
                self._pending_handoff_prompt = None

            # Create message content from analysis and plan, or use raw response if raw_content is enabled
            if (self.options.trajectory_config or {}).get("raw_content", False):
                # Use the raw LLM response content for SFT data export
                message_content = llm_response.content
            else:
                # Parse into structured format (analysis + plan)
                message_parts = []
                if analysis:
                    message_parts.append(f"Analysis: {analysis}")
                if plan:
                    message_parts.append(f"Plan: {plan}")
                message_content = "\n".join(message_parts) if message_parts else ""

            self._context.n_input_tokens = chat.total_input_tokens
            self._context.n_output_tokens = chat.total_output_tokens
            self._context.n_cache_tokens = chat.total_cache_tokens
            self._context.cost_usd = chat.total_cost if chat.total_cost > 0 else None

            if feedback and "ERROR:" in feedback:
                prompt = (
                    f"Previous response had parsing errors:\n{feedback}\n\n"
                    f"Please fix these issues and provide a proper "
                    f"{self._get_error_response_type()}."
                )
                # For error cases, we still want to record the step
                # Use the raw response as the message since parsing failed
                cache_tokens_used = chat.total_cache_tokens - tokens_before_cache
                step_cost = chat.total_cost - cost_before

                if llm_response.model_name:
                    self._last_response_model_name = llm_response.model_name
                self._trajectory_steps.append(
                    Step(
                        step_id=len(self._trajectory_steps) + 1,
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        source="agent",
                        model_name=llm_response.model_name or self._model_name,
                        message=llm_response.content,
                        reasoning_content=llm_response.reasoning_content,
                        observation=Observation(
                            results=[
                                ObservationResult(
                                    content=prompt,
                                )
                            ]
                        ),
                        metrics=Metrics(
                            prompt_tokens=chat.total_input_tokens - tokens_before_input,
                            completion_tokens=chat.total_output_tokens
                            - tokens_before_output,
                            cached_tokens=cache_tokens_used
                            if cache_tokens_used > 0
                            else None,
                            cost_usd=step_cost if step_cost > 0 else None,
                            prompt_token_ids=llm_response.prompt_token_ids,
                            completion_token_ids=llm_response.completion_token_ids,
                            logprobs=llm_response.logprobs,
                        ),
                    )
                )
                continue

            timeout_occurred, terminal_output = await self._execute_commands(
                commands,
                self._session,
            )

            # Capture the pending completion state before potentially modifying it
            was_pending_completion = self._pending_completion

            # Construct the observation (what gets sent back to the LLM)
            if is_task_complete:
                if self._pending_completion:
                    observation = self._render_observation(terminal_output)
                else:
                    self._pending_completion = True
                    observation = self._get_completion_confirmation_message(
                        terminal_output
                    )
            else:
                self._pending_completion = False
                if feedback and "WARNINGS:" in feedback:
                    observation = (
                        f"Previous response had warnings:\n{feedback}\n\n"
                        f"{self._render_observation(terminal_output)}"
                    )
                else:
                    observation = self._render_observation(terminal_output)

            # Record the step in trajectory
            cache_tokens_used = chat.total_cache_tokens - tokens_before_cache
            step_cost = chat.total_cost - cost_before

            # Create tool_calls array from commands and task completion
            # Note: Although Terminus 2 doesn't offer native tool calling (it uses text-based command parsing),
            # we represent parsed commands as tool calls for better trajectory analysis and compatibility with tooling.
            # However, when raw_content mode is enabled, we skip tool_calls generation to preserve the raw LLM response.
            tool_calls: list[ToolCall] | None = None
            observation_results: list[ObservationResult] = []

            if not (self.options.trajectory_config or {}).get("raw_content", False):
                # Only create tool_calls when NOT in raw_content mode
                tool_calls_list: list[ToolCall] = []

                if commands:
                    for i, cmd in enumerate(commands):
                        tool_call_id = f"call_{episode}_{i + 1}"
                        tool_calls_list.append(
                            ToolCall(
                                tool_call_id=tool_call_id,
                                function_name="bash_command",
                                arguments={
                                    "keystrokes": cmd.keystrokes,
                                    "duration": cmd.duration_sec,
                                },
                            )
                        )

                    # Multi-command batches share one terminal output, so only
                    # single-command observations can be linked precisely.
                    observation_results.append(
                        ObservationResult(
                            source_call_id=_terminal_observation_source_call_id(
                                commands, episode
                            ),
                            content=observation,
                        )
                    )

                # Add task_complete as a tool call if the agent marked the task complete
                if is_task_complete:
                    task_complete_call_id = f"call_{episode}_task_complete"
                    tool_calls_list.append(
                        ToolCall(
                            tool_call_id=task_complete_call_id,
                            function_name="mark_task_complete",
                            arguments={},
                        )
                    )
                    # If there are no commands, we still need to add an observation result
                    if not commands:
                        observation_results.append(
                            ObservationResult(
                                content=observation,
                            )
                        )
                elif not commands:
                    # No commands and no task completion, just the observation
                    observation_results.append(
                        ObservationResult(
                            content=observation,
                        )
                    )

                tool_calls = tool_calls_list or None
            else:
                # In raw_content mode, just add observation without tool_calls
                observation_results.append(
                    ObservationResult(
                        content=observation,
                    )
                )

            # Build the step object using Pydantic models
            if llm_response.model_name:
                self._last_response_model_name = llm_response.model_name
            self._trajectory_steps.append(
                Step(
                    step_id=len(self._trajectory_steps) + 1,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    source="agent",
                    model_name=llm_response.model_name or self._model_name,
                    message=message_content,
                    reasoning_content=llm_response.reasoning_content,
                    tool_calls=tool_calls,
                    observation=Observation(results=observation_results),
                    metrics=Metrics(
                        prompt_tokens=chat.total_input_tokens - tokens_before_input,
                        completion_tokens=chat.total_output_tokens
                        - tokens_before_output,
                        cached_tokens=cache_tokens_used
                        if cache_tokens_used > 0
                        else None,
                        cost_usd=step_cost if step_cost > 0 else None,
                        prompt_token_ids=llm_response.prompt_token_ids,
                        completion_token_ids=llm_response.completion_token_ids,
                        logprobs=llm_response.logprobs,
                    ),
                )
            )

            # Dump trajectory after every episode to ensure we persist even if program terminates
            self._dump_trajectory()

            if is_task_complete:
                if was_pending_completion:
                    # Task is confirmed complete (this is the second time task_complete was True), return
                    return
                else:
                    # First completion attempt - ask for confirmation and continue
                    prompt = observation
                    continue

            prompt = observation

    def _reset_per_run_state(self) -> None:
        """Reset all per-run state. The same Terminus2 instance is reused
        across multiple `run()` invocations in multi-step trials, so any
        accumulator that should be scoped to a single step must be reset here.
        """
        self._trajectory_steps = []
        self._api_request_times = []
        self._n_episodes = 0
        self._summarization_count = 0
        self._subagent_metrics = SubagentMetrics()
        self._subagent_rollout_details = []
        self._pending_completion = False
        self._previous_observation = None
        # A stale pending job would make the next step wait on a task from a
        # previous episode, so both the handle and the tag counter reset here.
        self._pending_task = None
        self._task_seq = 0
        self._pending_subagent_refs = None
        self._pending_handoff_prompt = None
        self._session_id = (
            self.options.session_id or self.session_id or str(uuid.uuid4())
        )
        session_id_headers = {
            name: self._session_id for name in self._session_id_headers or []
        }
        if session_id_headers:
            extra_headers = self._llm_call_kwargs.setdefault("extra_headers", {})
            if not isinstance(extra_headers, dict):
                raise ValueError("llm_call_kwargs.extra_headers must be a mapping")
            extra_headers.update(session_id_headers)

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        self._reset_per_run_state()
        self._chat = Chat(
            self._llm, interleaved_thinking=self.options.interleaved_thinking
        )
        self._context = context

        if self._session is None:
            raise RuntimeError("Session is not set")

        # Get the terminal state for the initial prompt
        terminal_state = self._limit_output_length(
            await self._session.get_incremental_output()
        )

        augmented_instruction = instruction
        if self.mcp_servers:
            mcp_info = "\n\nMCP Servers:\nThe following MCP servers are available for this task.\n"
            for s in self.mcp_servers:
                if s.transport == "stdio":
                    args_str = " ".join(s.args)
                    mcp_info += f"- {s.name}: stdio transport, command: {s.command} {args_str}\n"
                else:
                    mcp_info += f"- {s.name}: {s.transport} transport, url: {s.url}\n"
            augmented_instruction = instruction + mcp_info

        skills_section = await self._build_skills_section(environment)
        if skills_section:
            augmented_instruction += skills_section

        initial_prompt = self._prompt_template.format(
            instruction=augmented_instruction,
            terminal_state=terminal_state,
        )

        # Render-time contract: verify the task really landed in the prompt. Without
        # this, a template edit can silently turn every episode into guesswork.
        _probe = " ".join((augmented_instruction or "").split())[:80]
        if _probe and _probe not in " ".join(initial_prompt.split()):
            raise ValueError(
                "Rendered initial prompt does not contain the task instruction; "
                "refusing to start an episode where the agent would have to guess the task."
            )

        self._trajectory_steps.append(
            Step(
                step_id=1,
                timestamp=datetime.now(timezone.utc).isoformat(),
                source="user",
                message=initial_prompt,
            )
        )

        try:
            await self._run_agent_loop(
                initial_prompt=initial_prompt,
                chat=self._chat,
                original_instruction=instruction,
            )
        finally:
            # Always capture metrics and rollout details even if the agent times out or errors
            # Combine main chat rollout details with subagent rollout details
            context.rollout_details = (
                self._chat.rollout_details + self._subagent_rollout_details
            )

            # Include subagent metrics in context totals
            context.n_input_tokens = (
                self._chat.total_input_tokens
                + self._subagent_metrics.total_prompt_tokens
            )
            context.n_output_tokens = (
                self._chat.total_output_tokens
                + self._subagent_metrics.total_completion_tokens
            )
            context.n_cache_tokens = (
                self._chat.total_cache_tokens
                + self._subagent_metrics.total_cached_tokens
            )
            total_cost = self._chat.total_cost + self._subagent_metrics.total_cost_usd
            context.cost_usd = total_cost if total_cost > 0 else None
            context.metadata = {
                "n_episodes": self._n_episodes,
                "api_request_times_msec": self._api_request_times,
                "summarization_count": self._summarization_count,
            }
            if self.options.store_all_messages:
                context.metadata["all_messages"] = self._chat.messages

            # Dump trajectory to JSON
            self._dump_trajectory()

    # ===== Trajectory-related helper functions =====

    @staticmethod
    def _remove_metrics_from_copied_steps(steps: list[Step]) -> None:
        """Remove metrics from copied trajectory steps and mark as copied context.

        Args:
            steps: List of trajectory steps to modify in-place
        """
        for step in steps:
            # Mark all copied steps with is_copied_context=True
            step.is_copied_context = True

            # Remove metrics to avoid duplication
            if step.metrics:
                step.metrics = None
                if step.extra is None:
                    step.extra = {}
                step.extra["note"] = (
                    "Metrics omitted to avoid duplication - already recorded in parent trajectory"
                )

    def _prepare_copied_trajectory_steps(
        self, steps_to_include: int
    ) -> tuple[list[Step], int]:
        """Prepare trajectory steps for subagent by copying and removing metrics.

        Args:
            steps_to_include: Number of steps to include from main trajectory

        Returns:
            Tuple of (copied_steps, next_step_id)
        """
        copied_steps = copy.deepcopy(self._trajectory_steps[:steps_to_include])
        self._remove_metrics_from_copied_steps(copied_steps)
        next_step_id = len(copied_steps) + 1
        return copied_steps, next_step_id

    def _append_subagent_response_step(
        self,
        steps: list[Step],
        step_id: int,
        response: LLMResponse,
        usage_info,
        subagent_name: str,
    ) -> None:
        """Append a response step with conditional metrics to trajectory steps.

        Args:
            steps: List of steps to append to
            step_id: ID for the new step
            response: LLM response
            usage_info: Usage info (may be None)
            subagent_name: Name of subagent for warning message
        """
        if usage_info:
            steps.append(
                Step(
                    step_id=step_id,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    source="agent",
                    model_name=response.model_name or self._model_name,
                    message=response.content,
                    reasoning_content=response.reasoning_content,
                    metrics=Metrics(
                        prompt_tokens=usage_info.prompt_tokens,
                        completion_tokens=usage_info.completion_tokens,
                        cached_tokens=usage_info.cache_tokens,
                        cost_usd=usage_info.cost_usd
                        if usage_info.cost_usd > 0
                        else None,
                        prompt_token_ids=response.prompt_token_ids,
                        completion_token_ids=response.completion_token_ids,
                        logprobs=response.logprobs,
                    ),
                )
            )
        else:
            self.logger.debug(f"Failed to get token usage for {subagent_name}")
            steps.append(
                Step(
                    step_id=step_id,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    source="agent",
                    model_name=response.model_name or self._model_name,
                    message=response.content,
                    reasoning_content=response.reasoning_content,
                )
            )

    def _save_subagent_trajectory(
        self,
        session_id: str,
        agent_name: str,
        steps: list[Step],
        usage_info,
        filename_suffix: str,
        summary_text: str,
    ) -> SubagentTrajectoryRef:
        """Save a subagent trajectory to disk and return its reference.

        Args:
            session_id: Session ID for the subagent
            agent_name: Name of the subagent (e.g., "terminus-2-summarization-summary")
            steps: List of trajectory steps
            usage_info: Usage information from LLM response
            filename_suffix: Suffix for trajectory filename (e.g., "summary", "questions", "answers")
            summary_text: Human-readable summary for the trajectory ref extra field

        Returns:
            SubagentTrajectoryRef for inclusion in parent trajectory
        """
        total_prompt, total_completion, total_cached, total_cost = (
            self._extract_usage_metrics(usage_info)
        )

        trajectory = Trajectory(
            session_id=session_id,
            agent=Agent(
                name=agent_name,
                version=self.version() or "unknown",
                model_name=self._model_name,
                extra={
                    "parent_session_id": self._session_id,
                    "summarization_index": self._summarization_count,
                },
            ),
            steps=steps,
            final_metrics=FinalMetrics(
                total_prompt_tokens=total_prompt,
                total_completion_tokens=total_completion,
                total_cached_tokens=total_cached,
                total_cost_usd=total_cost if total_cost > 0 else None,
            ),
        )

        trajectory_path = (
            self.logs_dir
            / f"trajectory.summarization-{self._summarization_count}-{filename_suffix}.json"
        )
        try:
            with open(trajectory_path, "w") as f:
                f.write(format_trajectory_json(trajectory.to_json_dict()))
            self.logger.debug(
                f"{filename_suffix.capitalize()} subagent trajectory saved to {trajectory_path}"
            )
        except Exception as save_error:
            self.logger.error(
                f"Failed to save {filename_suffix} subagent trajectory: {save_error}"
            )

        return SubagentTrajectoryRef(
            session_id=session_id,
            trajectory_path=str(trajectory_path.name),
            extra={"summary": summary_text},
        )

    def _convert_chat_messages_to_steps(
        self,
        chat_messages: list[dict[str, Any]],
        additional_user_message: str | None = None,
        mark_as_copied: bool = False,
    ) -> list[Step]:
        """Convert chat messages to trajectory steps.

        Args:
            chat_messages: List of chat messages with 'role' and 'content' fields
            additional_user_message: Optional additional user message to append as final step
            mark_as_copied: If True, mark all steps with is_copied_context=True (for continuation trajectories)

        Returns:
            List of Step objects representing the chat history
        """
        steps = []
        step_id = 1

        for msg in chat_messages:
            role = msg["role"]
            content = msg["content"]

            # Map chat role to trajectory source
            if role == "assistant":
                source = "agent"
                step = Step(
                    step_id=step_id,
                    source=source,
                    message=content,
                    model_name=self._last_response_model_name or self._model_name,
                )
            else:
                source = role
                step = Step(
                    step_id=step_id,
                    source=source,
                    message=content,
                )

            # Mark as copied context if this is for a continuation trajectory
            if mark_as_copied:
                step.is_copied_context = True

            steps.append(step)
            step_id += 1

        # Add the additional user message if provided
        # Note: The additional user message is NOT marked as copied since it's the new handoff prompt
        if additional_user_message:
            steps.append(
                Step(
                    step_id=step_id,
                    source="user",
                    message=additional_user_message,
                )
            )

        return steps

    def _split_trajectory_on_summarization(self, handoff_prompt: str) -> None:
        """Split trajectory on summarization when linear_history is enabled.

        Saves current trajectory segment and resets for continuation with full linear history.

        Args:
            handoff_prompt: The handoff prompt containing answers
        """
        # Save current trajectory segment before creating a continuation
        # When _summarization_count is 1, dump to trajectory.json (continuation_index = 0)
        # When _summarization_count is 2, dump to trajectory.cont-1.json (continuation_index = 1)
        self._dump_trajectory_with_continuation_index(self._summarization_count - 1)

        # Create new session_id for continuation
        self._session_id = (
            f"{self._session_id.split('-cont-')[0]}-cont-{self._summarization_count}"
        )

        # After dumping the trajectory till the summarization stage, reset trajectory by
        # converting from chat messages (excluding the last response which will be added
        # by the normal agent loop flow). Mark all these steps as copied context since they
        # were already present in the previous trajectory segment.
        if self._chat:
            self._trajectory_steps = self._convert_chat_messages_to_steps(
                self._chat.messages[:-1], mark_as_copied=True
            )

    def _dump_trajectory_with_continuation_index(self, continuation_index: int) -> None:
        """Dump trajectory data to JSON file with specified continuation index.

        Args:
            continuation_index: The continuation index to use for filename and metadata.
                               For the initial trajectory, use 0.
                               For the first continuation, use 1, etc.
        """
        if not self._context:
            self.logger.debug("No context available, skipping trajectory dump")
            return

        # Construct the trajectory using Pydantic models for validation
        final_metrics = FinalMetrics(
            total_prompt_tokens=self._context.n_input_tokens,
            total_completion_tokens=self._context.n_output_tokens,
            total_cached_tokens=self._context.n_cache_tokens or 0,
            total_cost_usd=self._context.cost_usd if self._context.cost_usd else None,
        )

        agent_extra: dict[str, Any] = {
            "parser": self.options.parser_name,
        }
        if self.options.temperature is not None:
            agent_extra["temperature"] = self.options.temperature
        if self.options.llm_kwargs:
            agent_extra["llm_kwargs"] = self.options.llm_kwargs
        if (self.options.trajectory_config or {}).get(
            "linear_history", False
        ) and continuation_index > 0:
            agent_extra["continuation_index"] = continuation_index

        # Determine if this trajectory will be continued
        # In linear_history mode, when saving during summarization (i.e., continuation_index < _summarization_count),
        # this trajectory will have a continuation
        continued_trajectory_ref = None
        if (self.options.trajectory_config or {}).get(
            "linear_history", False
        ) and continuation_index < self._summarization_count:
            # This trajectory segment will be continued in the next file
            next_continuation_index = continuation_index + 1
            continued_trajectory_ref = f"trajectory.cont-{next_continuation_index}.json"

        trajectory = Trajectory(
            session_id=self._session_id,
            agent=Agent(
                name=self.name(),
                version=self.version() or "unknown",
                model_name=self._model_name,
                extra=agent_extra,
            ),
            steps=self._trajectory_steps,
            final_metrics=final_metrics,
            continued_trajectory_ref=continued_trajectory_ref,
        )

        # Determine trajectory filename based on continuation index
        if (self.options.trajectory_config or {}).get(
            "linear_history", False
        ) and continuation_index > 0:
            trajectory_path = (
                self.logs_dir / f"trajectory.cont-{continuation_index}.json"
            )
        else:
            trajectory_path = self.logs_dir / "trajectory.json"

        try:
            with open(trajectory_path, "w") as f:
                json_str = format_trajectory_json(trajectory.to_json_dict())
                f.write(json_str)
            self.logger.debug(f"Trajectory dumped to {trajectory_path}")
        except Exception as e:
            self.logger.error(f"Failed to dump trajectory: {e}")

    def _dump_trajectory(self) -> None:
        """Dump trajectory data to JSON file following ATIF format."""
        self._dump_trajectory_with_continuation_index(self._summarization_count)
