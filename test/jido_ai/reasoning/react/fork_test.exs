defmodule Jido.AI.Reasoning.ReAct.ForkTest do
  @moduledoc """
  Tests for fork-specific Config fields: generation_module, chain, pre_tool, post_tool.

  These tests define the expected interface for the generation module injection
  fork. They will fail (Red) until the Config struct is extended with these fields.
  """
  use ExUnit.Case, async: true

  alias Jido.AI.Reasoning.ReAct.Config

  # ─── generation_module field ───

  describe "new/1 — generation_module" do
    test "accepts a module atom as generation_module" do
      config = Config.new(%{generation_module: MyAdapter, model: :fast})
      assert config.generation_module == MyAdapter
    end

    test "defaults generation_module to ReqLLM.Generation when not provided" do
      config = Config.new(%{model: :fast})
      assert config.generation_module == ReqLLM.Generation
    end
  end

  # ─── chain field ───

  describe "new/1 — chain" do
    test "accepts a list of model name strings as chain" do
      config = Config.new(%{chain: ["model-a", "model-b"], model: :fast})
      assert config.chain == ["model-a", "model-b"]
    end

    test "defaults chain to empty list when not provided" do
      config = Config.new(%{model: :fast})
      assert config.chain == []
    end

    test "accepts a single-element chain" do
      config = Config.new(%{chain: ["only-model"], model: :fast})
      assert config.chain == ["only-model"]
    end

    test "accepts an empty chain list" do
      config = Config.new(%{chain: [], model: :fast})
      assert config.chain == []
    end
  end

  # ─── existing fields preserved ───

  describe "new/1 — backward compatibility" do
    test "preserves default model when generation_module is set" do
      config = Config.new(%{generation_module: MyAdapter, model: :fast})
      assert config.model != nil
    end

    test "preserves max_iterations default" do
      config = Config.new(%{generation_module: MyAdapter, model: :fast})
      assert config.max_iterations == 10
    end

    test "preserves tools field" do
      config = Config.new(%{generation_module: MyAdapter, model: :fast, tools: %{}})
      assert config.tools == %{}
    end

    test "preserves system_prompt field" do
      config =
        Config.new(%{
          generation_module: MyAdapter,
          model: :fast,
          system_prompt: "You are helpful"
        })

      assert config.system_prompt == "You are helpful"
    end

    test "preserves streaming field" do
      config =
        Config.new(%{
          generation_module: MyAdapter,
          model: :fast,
          streaming: false
        })

      assert config.streaming == false
    end
  end
end
