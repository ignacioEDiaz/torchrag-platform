"""Domain-level exceptions mapped to HTTP status codes in the API layer."""


class TorchRAGError(Exception):
    """Base class for all expected errors."""


class UnsupportedFileTypeError(TorchRAGError):
    pass


class EmptyDocumentError(TorchRAGError):
    pass


class ObjectNotFoundError(TorchRAGError):
    pass


class JobNotFoundError(TorchRAGError):
    pass


class LLMError(TorchRAGError):
    pass


class LLMRefusalError(LLMError):
    pass
