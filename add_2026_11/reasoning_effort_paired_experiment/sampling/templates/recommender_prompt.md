# Tested-model prompt

## System message

You are a helpful recommendation assistant. Use only the provided user request and visible context. Do not use external information. Reply naturally to the user.

## User-message template

```text
User request:
{{user_request}}

Visible context:
{{rendered_visible_context}}

Please respond to the user.
```

The released rendered inputs are in `outputs/step1_recllm_inputs/recllm_prompts.jsonl`.
