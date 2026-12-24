class PreparationError(Exception):
    """A stable, privacy-safe failure code."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code
