# Shared NVIDIA quota

Set both JSON environment variables identically on every API and review worker.
The following are **test values only**:

```dotenv
PLATFORM_COMPLETION_QUOTA={"user_requests":2,"global_requests":4,"window_seconds":60,"user_output_tokens":32768,"global_output_tokens":65536}
PLATFORM_EMBEDDING_QUOTA={"user_requests":3,"global_requests":6,"window_seconds":60}
```

Supply your own positive integer request allowances per authenticated account
and across the deployment, and a rolling window in seconds for each model.
Completion output-token limits are optional. Set them high enough to reserve the
largest requested output cap. Input tokenization and embedding token consumption
are known only after dispatch and have no enforced token budget.

PostgreSQL serializes admission per request class. A committed row permits one
outbound attempt, including an embedding retry. Failures, cancellations and
worker crashes retain reservations through their window. A successful completion
with valid output usage can release unused output tokens once. Existing usage
events continue to report actual provider metadata. Platform embeddings use the
shared allowance even during a personal BYOK conversation.

Missing policy, missing owner or unavailable quota storage blocks the platform
call. A saturated window returns 429 with the earliest expiry in Retry-After.
Failed background jobs need a new explicit request. The indexed attempt table
grows with traffic; expired entries no longer consume quota. Stop old API and
review workers before deploying so an older process cannot dispatch without enforcement.
