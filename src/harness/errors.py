class HarnessError(Exception):
    """Base for all expected, user-facing harness failures (exit code 2 at the CLI)."""


class ConfigError(HarnessError): ...


class DatasetError(HarnessError): ...


class ModelError(HarnessError): ...
