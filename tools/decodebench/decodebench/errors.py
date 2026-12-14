"""Error types. Callers map these to process exit codes."""


class DecodebenchError(Exception):
    """Base error for expected failures."""


class UsageError(DecodebenchError):
    """Bad arguments or a trace file the user can fix. Exit 2."""


class EndpointError(DecodebenchError):
    """The HTTP endpoint failed or returned a body we cannot time. Exit 3."""


class NoTokensError(DecodebenchError):
    """The stream produced nothing to score. Exit 4."""


class GpuRequiredError(DecodebenchError):
    """--require-gpu was set and nvidia-smi produced no samples. Exit 5."""
