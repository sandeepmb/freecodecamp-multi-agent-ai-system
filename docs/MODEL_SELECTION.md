# Model Selection Guide

The agents and opt-in DeepEval evaluations use the same hosted model settings.
Choose a model that can generate text, return JSON objects, and continue a
conversation after receiving a tool result.

## Select a provider

- Use `LLM_PROVIDER=gemini` for the native Gemini Developer API. Set
  `LLM_MODEL` to the Gemini model ID and leave `LLM_BASE_URL` blank.
- Use `LLM_PROVIDER=openai_compatible` for a Chat Completions endpoint such
  as Groq, OpenAI, or OpenRouter. Set `LLM_BASE_URL` to the provider's API
  base URL and `LLM_MODEL` to its full model ID.

Set `LLM_API_KEY` locally for the selected provider. Process environment
variables override the repository's `.env` file. See the
[provider examples and smoke test](../README.md#hosted-llm-provider-configuration).

## Agent settings

The Curriculum Planner and Quiz Generator grader request JSON at temperature
0.1. Question generation and coaching request JSON at 0.4. The Explainer
requests tool-capable text at 0.3. Models with fixed sampling use their own
defaults. The native Gemini adapter retains thought signatures in tool
histories.

Native Gemini was tested with `gemini-3.5-flash-lite`. Generic endpoints are
covered by mocked requests. Run the smoke test for the exact provider and
model before relying on it. Model capabilities, quota, and response quality
vary by provider. The offline suite uses mocks, and live evaluations make
billable requests according to the configured provider's terms.
