# Folio design notes

## Engine (Track B)

### Request lifecycle

Every request is a `Sequence` (in `folio/interfaces.py`) with one of six statuses.

```mermaid
stateDiagram-v2
    [*] --> WAITING: add_request
    WAITING --> RUNNING: admitted (memory available)
    RUNNING --> PREEMPTED: memory needed by others
    PREEMPTED --> RUNNING: re-admitted (prefill again)
    RUNNING --> FINISHED_STOPPED: end-of-sequence or stop string
    RUNNING --> FINISHED_LENGTH: reached max_tokens
    WAITING --> FINISHED_ABORTED: client disconnected
    RUNNING --> FINISHED_ABORTED: client disconnected
    PREEMPTED --> FINISHED_ABORTED: client disconnected
    FINISHED_STOPPED --> [*]
    FINISHED_LENGTH --> [*]
    FINISHED_ABORTED --> [*]
```
