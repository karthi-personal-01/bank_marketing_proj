class ProjectError(Exception):
    """Base class for expected project errors."""


class DataLoadError(ProjectError):
    """Raised when the source dataset cannot be loaded."""


class DataValidationError(ProjectError):
    """Raised when the dataset does not match the required schema."""


class DataCleaningError(ProjectError):
    """Raised when the dataset cannot be safely cleaned or saved."""


class ModelTrainingError(ProjectError):
    """Raised when model training cannot produce any usable model."""