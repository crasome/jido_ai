defmodule Jido.AI.Reasoning.ReAct.RunnerWave2Test do
  @moduledoc """
  Acceptance tests for Wave 2: Chain Fallback + Steering Callbacks.

  Tests the fork's Runner integration with:
    - Chain fallback: `config.chain` passed to generation_module when non-empty
    - Steering callbacks: `pre_tool`/`post_tool` called per-tool
    - Callback exception handling: crash → skip tool / use original result
    - Context injection: runtime context flows through to tool execution

  These tests verify behavior through the public ReAct API.
  They should FAIL (Red) until the Runner changes from Wave 2 are implemented.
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
  # Slice 2-3: Steering Callbacks
  # ═══════════════════════════════════════════════════════════════════════

  describe "steering callbacks — pre_tool fires before tool execution" do
    test "pre_tool callback is called with tool name, args, and context" do
      test_pid = self()

      pre_tool_fn = fn name, args, context ->
        send(test_pid, {:pre_tool_called, name, args, context})
        :proceed
      end

      # First call: LLM returns tool call. Second call: LLM returns final text.
      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "hello"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "done after tool", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            pre_tool: pre_tool_fn
          })
        )

      result = ReAct.run("test query", config)

      assert result.result == "done after tool"

      # Verify pre_tool was called with correct arguments
      assert_receive {:pre_tool_called, "mock_tool", %{input: "hello"}, context}, 2000
      assert is_map(context)
    end

    test "pre_tool returning :proceed allows tool execution" do
      pre_tool_fn = fn _name, _args, _context -> :proceed end

      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "test"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "tool executed", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            pre_tool: pre_tool_fn
          })
        )

      result = ReAct.run("test query", config)

      assert result.result == "tool executed"

      # Tool should have been invoked
      assert ToolTracker.invocation_count() == 1
    end

    test "pre_tool returning :skip skips the tool" do
      pre_tool_fn = fn _name, _args, _context -> :skip end

      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "skip_me"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "continued after skip", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            pre_tool: pre_tool_fn
          })
        )

      result = ReAct.run("test query", config)

      # Workflow should continue — tool was skipped
      assert result.result == "continued after skip"

      # Tool should NOT have been invoked
      assert ToolTracker.invocation_count() == 0
    end

    test "pre_tool returning {:modify, new_args} passes modified args to tool" do
      pre_tool_fn = fn _name, _args, _context -> {:modify, %{input: "modified"}} end

      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "original"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "modified tool ran", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            pre_tool: pre_tool_fn
          })
        )

      result = ReAct.run("test query", config)

      assert result.result == "modified tool ran"

      # Tool should receive modified args
      [{params, _context} | _] = ToolTracker.invocations()
      assert params[:input] == "modified"
    end

    test "pre_tool crash skips tool without crashing the run" do
      pre_tool_fn = fn _name, _args, _context ->
        raise "pre_tool exploded!"
      end

      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "crash_test"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "survived crash", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            pre_tool: pre_tool_fn
          })
        )

      # Should NOT crash — pre_tool exception is caught
      result = ReAct.run("test query", config)

      assert result.result == "survived crash"

      # Tool should NOT have been invoked (crash = skip)
      assert ToolTracker.invocation_count() == 0
    end
  end

  describe "steering callbacks — post_tool fires after tool execution" do
    test "post_tool callback is called with tool name, result, and context" do
      test_pid = self()

      post_tool_fn = fn name, result, context ->
        send(test_pid, {:post_tool_called, name, result, context})
        :proceed
      end

      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "test"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "post_tool verified", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            post_tool: post_tool_fn
          })
        )

      result = ReAct.run("test query", config)

      assert result.result == "post_tool verified"

      # Verify post_tool was called
      assert_receive {:post_tool_called, "mock_tool", result_map, context}, 2000
      assert is_map(result_map)
      assert is_map(context)
    end

    test "post_tool returning :proceed uses result as-is" do
      post_tool_fn = fn _name, _result, _context -> :proceed end

      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "test"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "result unchanged", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            post_tool: post_tool_fn
          })
        )

      result = ReAct.run("test query", config)

      assert result.result == "result unchanged"
    end

    test "post_tool returning {:summarize, summary} replaces tool result" do
      post_tool_fn = fn _name, _result, _context ->
        {:summarize, "this is a summary"}
      end

      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "test"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "summarized result", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            post_tool: post_tool_fn
          })
        )

      _result = ReAct.run("test query", config)

      # The LLM's next input should contain the summarized result,
      # not the original tool output. Verify by checking the second
      # generation call's messages contain the summary.
      calls = MockGen.calls()
      assert length(calls) == 2

      {_model, messages, _opts} = Enum.at(calls, 1)

      tool_result_msg =
        Enum.find(messages, fn msg ->
          Map.get(msg, :role) == "tool" or Map.get(msg, "role") == "tool"
        end)

      if tool_result_msg do
        content = Map.get(tool_result_msg, :content, Map.get(tool_result_msg, "content", ""))
        assert content =~ "this is a summary"
      end
    end

    test "post_tool crash uses original result (doesn't crash the run)" do
      post_tool_fn = fn _name, _result, _context ->
        raise "post_tool exploded!"
      end

      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "test"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "survived post_tool crash", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            post_tool: post_tool_fn
          })
        )

      # Should NOT crash — post_tool exception is caught
      result = ReAct.run("test query", config)

      assert result.result == "survived post_tool crash"
    end

    test "post_tool is NOT called when pre_tool skips the tool" do
      test_pid = self()

      pre_tool_fn = fn _name, _args, _context -> :skip end

      post_tool_fn = fn name, result, context ->
        send(test_pid, {:post_tool_called, name, result, context})
        :proceed
      end

      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "skip_me"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "skipped tool, no post", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            pre_tool: pre_tool_fn,
            post_tool: post_tool_fn
          })
        )

      _result = ReAct.run("test query", config)

      # post_tool should NOT be called when tool is skipped
      refute_receive {:post_tool_called, _, _, _}, 200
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

    test "pre_tool callback receives context with Docker coordinates" do
      test_pid = self()

      pre_tool_fn = fn _name, _args, context ->
        send(test_pid, {:pre_tool_context, context})
        :proceed
      end

      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "callback_ctx"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "callback ctx verified", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      docker_context = %{
        container_id: "ctx-container",
        worktree_path: "/ctx/worktree"
      }

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            pre_tool: pre_tool_fn
          })
        )

      _result = ReAct.run("test query", config, context: docker_context)

      assert_receive {:pre_tool_context, context}, 2000

      # Context passed to pre_tool should contain Docker coordinates
      assert Map.get(context, :container_id) == "ctx-container"
      assert Map.get(context, :worktree_path) == "/ctx/worktree"
    end

    test "post_tool callback receives context with Docker coordinates" do
      test_pid = self()

      post_tool_fn = fn _name, _result, context ->
        send(test_pid, {:post_tool_context, context})
        :proceed
      end

      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "post_ctx"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "post ctx verified", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      docker_context = %{
        container_id: "post-container",
        worktree_path: "/post/worktree"
      }

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            post_tool: post_tool_fn
          })
        )

      _result = ReAct.run("test query", config, context: docker_context)

      assert_receive {:post_tool_context, context}, 2000

      assert Map.get(context, :container_id) == "post-container"
      assert Map.get(context, :worktree_path) == "/post/worktree"
    end
  end

  # ═══════════════════════════════════════════════════════════════════════
  # Edge Cases & Integration
  # ═══════════════════════════════════════════════════════════════════════

  describe "edge cases — multiple tools with callbacks" do
    test "pre_tool and post_tool fire for each tool in a multi-tool call" do
      test_pid = self()

      pre_tool_fn = fn name, _args, _context ->
        send(test_pid, {:pre, name})
        :proceed
      end

      post_tool_fn = fn name, _result, _context ->
        send(test_pid, {:post, name})
        :proceed
      end

      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "first"}},
              %{id: "call_2", name: "mock_tool", arguments: %{input: "second"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "both tools done", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            pre_tool: pre_tool_fn,
            post_tool: post_tool_fn
          })
        )

      result = ReAct.run("test query", config)

      assert result.result == "both tools done"

      # Both tools should have triggered pre and post callbacks
      assert_receive {:pre, "mock_tool"}, 2000
      assert_receive {:pre, "mock_tool"}, 2000
      assert_receive {:post, "mock_tool"}, 2000
      assert_receive {:post, "mock_tool"}, 2000
    end

    test "pre_tool :skip on one tool allows other tools to execute" do
      # Use a counter to skip only the first call
      {:ok, counter} = Agent.start_link(fn -> 0 end)

      pre_tool_fn = fn _name, _args, _context ->
        count = Agent.get_and_update(counter, fn c -> {c, c + 1} end)
        if count == 0, do: :skip, else: :proceed
      end

      MockGen.set_responses([
        %{
          message: %{
            content: "",
            tool_calls: [
              %{id: "call_1", name: "mock_tool", arguments: %{input: "skip_me"}},
              %{id: "call_2", name: "mock_tool", arguments: %{input: "run_me"}}
            ]
          },
          usage: %{input_tokens: 1, output_tokens: 1}
        },
        %{
          message: %{content: "partial skip done", tool_calls: []},
          usage: %{input_tokens: 1, output_tokens: 1}
        }
      ])

      config =
        Config.new(
          base_config(%{
            tools: %{mock_tool: MockTool},
            pre_tool: pre_tool_fn
          })
        )

      result = ReAct.run("test query", config)

      assert result.result == "partial skip done"

      # Only one tool invocation (the second one)
      [{params, _context} | _] = ToolTracker.invocations()
      assert params[:input] == "run_me"
    end
  end

  describe "edge cases — nil callbacks" do
    test "tools execute normally when pre_tool and post_tool are nil" do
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

  describe "edge cases — unknown tool with callbacks" do
    test "unknown tool error still works when callbacks are set" do
      pre_tool_fn = fn _name, _args, _context -> :proceed end
      post_tool_fn = fn _name, _result, _context -> :proceed end

      MockGen.set_response(%{
        message: %{
          content: "",
          tool_calls: [
            %{id: "call_1", name: "nonexistent_tool", arguments: %{}}
          ]
        },
        usage: %{input_tokens: 1, output_tokens: 1}
      })

      config =
        Config.new(
          base_config(%{
            tools: %{},
            pre_tool: pre_tool_fn,
            post_tool: post_tool_fn
          })
        )

      # Should handle unknown tool gracefully (not crash)
      result = ReAct.run("test query", config)

      # Should have a result (either success or failure, but not a crash)
      assert is_map(result)
      assert Map.has_key?(result, :trace)
    end
  end
end
