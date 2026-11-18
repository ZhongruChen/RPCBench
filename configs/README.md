# Configuration

- `judge_runtime.yaml` contains repository-relative paths and non-secret runtime settings.
- `judge_models.example.yaml` contains credential placeholders and example OpenAI-compatible endpoints.

For an API rerun, copy `judge_models.example.yaml` to `judge_models.local.yaml`, replace the endpoint, model, authentication header, and key values for the provider actually used, and pass the local file to the Step 3 commands. Files matching `*.local.yaml` are ignored.

The Step 3 HTTP client sends an OpenAI-compatible chat-completions request. A native provider endpoint that uses a different request schema requires an adapter or compatible gateway.
