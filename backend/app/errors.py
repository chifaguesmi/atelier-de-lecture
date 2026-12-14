"""Exceptions applicatives (gérées de façon centralisée par l'API)."""


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class LLMUnavailableError(AppError):
    status_code = 503
    code = "llm_unavailable"


class ModelMissingError(AppError):
    status_code = 503
    code = "model_missing"


class LLMOutputError(AppError):
    status_code = 502
    code = "llm_invalid_output"


class StoreUnavailableError(AppError):
    status_code = 503
    code = "store_unavailable"


class EmptyCorpusError(AppError):
    status_code = 409
    code = "empty_corpus"


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ValidationAppError(AppError):
    status_code = 422
    code = "validation_error"
