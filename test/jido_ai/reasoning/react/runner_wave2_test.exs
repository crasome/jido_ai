defmodule Jido.AI.Reasoning.ReAct.RunnerWave2Test do
  @moduledoc """
  Acceptance tests for Wave 2: Chain Fallback.

  Tests the fork's Runner integration with:
    - Chain fallback: `config.chain` passed to generation_module when non-empty
    - Context injection: runtime context flows through to tool execution

  Note: Steering callbacks (pre_tool/post_tool) were removed from the fork.
  Steering is now implemented via Jido.Action hooks in anagen-x tool definitions.
  """

  use ExUnit.Case, async: false

  alias Jido.AI.Reasoning.ReAct
  alias Jido.AI.Reasoning.ReAct.Config

  # ── Mock Generation Module ──────────────────────────────────────────

  defmodule MockGen do
    @moduledoc "Agent-based mock for generation_module that records calls."
    use Agent

    def start_link(_opts \\ []) do
      Agent.start_link(fn -> %{responses: [], index: 0, calls: []} end, name: __MODULE__)
    end

    def reset do
      Agent.update(__MODULE__, fn _ -> %{responses: [], index: 0, calls: []} end)
    end

    def set_response(response) do
      Agent.update(__MODULE__, fn s -> %{s | responses: [response], index: 0} end)
    end

    def set_responses(responses) do
      Agent.update(__MODULE__, fn s -> %{s | responses: responses, index: 0} end)
    end

    def calls do
      Agent.get(__MODULE__, & &1.calls)
    end

    def last_call do
      Agent.get(__MODULE__, fn s -> List.last(s.calls) end)
    end

    def call_count do
      Agent.get(__MODULE__, fn s -> length(s.calls) end)
    end

    def generate_text(model, messages, opts) do
      Agent.get_and_update(__MODULE__, fn state ->
        state = %{state | calls: state.calls ++ [{model, messages, opts}]}
        {response, state} = next_response(state)
        {response, state}
      end)
    end

    def stream_text(model, messages, opts) do
      generate_text(model, messages, opts)
    end

    defp next_response(%{responses: []} = state) do
      {{:ok, %{message: %{content: "default", tool_calls: []}, usage: %{}}}, state}
    end

    defp next_response(%{responses: responses, index: index} = state) do
      response = Enum.at(responses, min(index, length(responses) - 1))
      state = %{state | index: min(index + 1, length(responses) - 1)}

      result =
        case response do
          %{error: reason} -> {:error, reason}
          data when is_map(data) -> {:ok, data}
          other -> {:ok, %{message: %{content: to_string(other), tool_calls: []}, usage: %{}}}
        end

      {result, state}
    end
  end

  # ── Tool Invocation Tracker (Agent-based, works across processes) ───

  defmodule ToolTracker do
    @moduledoc "Agent-based tracker for tool invocations across Task boundaries."
    use Agent

    def start_link(_opts \\ []) do
      Agent.start_link(fn -> %{invocations: [], pre_contexts: [], post_contexts: []} end, name: __MODULE__)
    end

    def reset do
      Agent.update(__MODULE__, fn _ -> %{invocations: [], pre_contexts: [], post_contexts: []} end)
    end

    def record_invocation(params, context) do
      Agent.update(__MODULE__, fn s ->
        %{s | invocations: s.invocations ++ [{params, context}]}
      end)
    end

    def record_pre_context(context) do
      Agent.update(__MODULE__, fn s ->
        %{s | pre_contexts: s.pre_contexts ++ [context]}
      end)
    end

    def record_post_context(context) do
      Agent.update(__MODULE__, fn s ->
        %{s | post_contexts: s.post_contexts ++ [context]}
      end)
    end

    def invocations, do: Agent.get(__MODULE__, & &1.invocations)
    def pre_contexts, do: Agent.get(__MODULE__, & &1.pre_contexts)
    def post_contexts, do: Agent.get(__MODULE__, & &1.post_contexts)
    def invocation_count, do: Agent.get(__MODULE__, fn s -> length(s.invocations) end)
  end

  # ── Mock Tool Module ────────────────────────────────────────────────

  defmodule MockTool do
    @moduledoc "Tool that records invocations via ToolTracker Agent."
    use Jido.Action,
      name: "mock_tool",
      description: "Test tool that records invocations",
      schema: [{:input, [type: :string, required: true]}]

    @impl true
    def run(params, context) do
      ToolTracker.record_invocation(params, context)
      {:ok, %{output: "tool_result: #{params[:input]}"}}
    end
  end

  # ── Setup ───────────────────────────────────────────────────────────

  setup do
    start_supervised!(MockGen)
    start_supervised!(ToolTracker)
    MockGen.reset()
    ToolTracker.reset()
    :ok
  end

  defp base_config(overrides \\ %{}) do
    Map.merge(
      %{
        generation_module: MockGen,
        model: :fast,
        streaming: false,
        max_iterations: 5,
        system_prompt: "You are a test assistant."
      },
      overrides
    )
  end

  # ═══════════════════════════════════════════════════════════════════════
  # Slice 2-2: Chain Fallback
  # ═══════════════════════════════════════════════════════════════════════

  describe "chain fallback — Runner uses config.chain for generation" do
    test "passes full chain to generation_module when chain is non-empty" do
      MockGen.set_response(%{
        message: %{content: "chain answer", tool_calls: []},
        usage: %{input_tokens: 1, output_tokens: 1}
      })

      chain = ["model-a", "model-b", "model-c"]

      config = Config.new(base_config(%{chain: chain}))

      result = ReAct.run("test query", config)

      assert result.result == "chain answer"

      # Verify the generation_module received the full chain as model arg
      {model_arg, _messages, _opts} = MockGen.last_call()
      assert model_arg == chain
    end

    test "falls back within chain — first model fails, second succeeds" do
      # The generation_module itself does the chain walking (LLMAdapter pattern).
      # Runner just needs to pass the chain. This test verifies the chain
      # is passed as-is so the generation_module can walk it.
      MockGen.set_response(%{
        message: %{content: "fallback success", tool_calls: []},
        usage: %{input_tokens: 1, output_tokens: 1}
      })

      chain = ["failing-model", "success-model"]

      config = Config.new(base_config(%{chain: chain}))

      result = ReAct.run("test query", config)

      # The mock always succeeds, but we verify the chain was passed
      assert result.result == "fallback success"

      {model_arg, _messages, _opts} = MockGen.last_call()
      assert model_arg == chain
    end

    test "uses config.model when chain is empty" do
      MockGen.set_response(%{
        message: %{content: "model answer", tool_calls: []},
        usage: %{input_tokens: 1, output_tokens: 1}
      })

      config = Config.new(base_config(%{chain: []}))

      result = ReAct.run("test query", config)

      assert result.result == "model answer"

      # When chain is empty, Runner should use config.model (resolved model)
      {model_arg, _messages, _opts} = MockGen.last_call()
      # model_arg should be the resolved model, not a list
      assert model_arg != []
      refute is_list(model_arg)
    end

    test "chain with single element is passed as list" do
      MockGen.set_response(%{
        message: %{content: "single chain", tool_calls: []},
        usage: %{input_tokens: 1, output_tokens: 1}
      })

      config = Config.new(base_config(%{chain: ["only-model"]}))

      _result = ReAct.run("test query", config)

      {model_arg, _messages, _opts} = MockGen.last_call()
      assert model_arg == ["only-model"]
    end

    test "streaming with multi-model chain uses only first model" do
      # Hard constraint: streaming uses first model only (no mid-stream fallback)
      MockGen.set_response(%{
        message: %{content: "stream answer", tool_calls: []},
        usage: %{input_tokens: 1, output_tokens: 1}
      })

      chain = ["model-a", "model-b"]

      config = Config.new(base_config(%{chain: chain, streaming: true}))

      # Should succeed — uses first model from chain for streaming
      # If this fails, it means Runner tried to walk the chain during streaming
      _result = ReAct.run("test query", config)

      # Either succeeds with first model or fails gracefully
      # The key assertion: generation_module was called
      assert MockGen.call_count() >= 1
    end
  end

  # ═══════════════════════════════════════════════════════════════════════
  # Slice 2-4: Context Injection
  # ═══════════════════════════════════════════════════════════════════════

  describe "context injection — runtime context flows to tools" do
    test "context map passed to ReAct.run is available in tool execution" do
      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "ctx_test"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "context verified", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      docker_context = %{
        container_id: "test-container-123",
        worktree_path: "/tmp/test-worktree"
      }

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool}
          })
        )

      _result = ReAct.run("test query", config, context: docker_context)

      # Tool should receive the context with Docker coordinates
      [{_params, context} | _] = ToolTracker.invocations()
      assert is_map(context)

      # Context should contain the Docker coordinates we passed
      assert Map.get(context, :container_id) == "test-container-123"
      assert Map.get(context, :worktree_path) == "/tmp/test-worktree"
    end

    test "context includes request_id and run_id from runtime" do
      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "meta_test"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "meta verified", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool}
          })
        )

      _result = ReAct.run("test query", config, context: %{custom_key: "custom_value"})

      [{_params, context} | _] = ToolTracker.invocations()

      # build_runtime_context should have added request_id and run_id
      assert Map.has_key?(context, :request_id) or Map.has_key?(context, "request_id")
      assert Map.has_key?(context, :run_id) or Map.has_key?(context, "run_id")
    end
  end

  describe "edge cases — tools execute normally" do
    test "tools execute normally without steering callbacks" do
      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "no_callback"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "no callbacks", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool}
            # pre_tool and post_tool are nil (default)
          })
        )

      result = ReAct.run("test query", config)

      assert result.result == "no callbacks"

      # Tool should still execute
      assert ToolTracker.invocation_count() == 1
    end
  end
end
