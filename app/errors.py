class AppError(Exception):
    """Base application error carrying an HTTP status code."""

    status_code: int = 500

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidFileError(AppError):
    """Wrong extension, bad magic bytes, corrupt or password-protected PDF."""

    status_code = 415


class PayloadTooLargeError(AppError):
    """Uploaded file exceeds max_upload_mb."""

    status_code = 413


class EmptyDocumentError(AppError):
    """Empty file or PDF with no extractable text."""

    status_code = 422


class NotFoundError(AppError):
    """Requested document ID does not exist."""

    status_code = 404


class LLMUnavailableError(AppError):
    """Provider timeout, rate limit, connection failure, or 5xx error."""

    status_code = 503


class LLMResponseError(AppError):
    """LLM responded, but output failed JSON or schema validation after retries."""

    status_code = 502