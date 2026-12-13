# Bug fix log

Both bugs passed the existing unit tests, which mocked the network.
Regression tests: `tests/test_a2a_integration.py`.

## Bug 1: A2A services fail on every request

- **Reproduce:** start `quiz_service.py`, send a `message/send` request.
- **Observed:** `'RequestContext' object has no attribute 'current_request'` (code -32603).
- **Localize:** `execute()` in `quiz_service.py` and `study_buddy.py` did not match the
  `a2a-sdk` 0.3.25 API. The same lines also tested the `Part` wrapper against `TextPart`
  and built a reply `Message` without a `messageId`.
- **Resolve:** read `context.message.parts`, unwrap `part.root`, reply with
  `new_agent_text_message`, and assert that the request has a message.

## Bug 2: client cannot reach either service

- **Reproduce:** call `delegate_quiz_task()` with the quiz service running.
- **Observed:** `404 Not Found` for `/tasks/send`.
- **Localize:** `send_task()` used an older protocol shape for the route, method and reply.
  A JSON-RPC error body would also have been returned as a result.
- **Resolve:** post `message/send` to `/`, read `result.parts[].text`, and turn
  JSON-RPC errors into `{"error": ...}`.
