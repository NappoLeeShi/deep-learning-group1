# Utils

## 1. Purpose

The `utils` package contains reusable utility functions that support the Lab 1 application.

These utilities provide common functionality that can be shared across different components without duplicating code.

## 2. Folder Structure

```text
utils/
├── __init__.py
├── logging.py
└── README.MD
```

| File | Description |
|---|---|
| `__init__.py` | Marks the directory as a Python package. |
| `logging.py` | Provides a utility for creating and configuring application loggers. |
| `README.MD` | Documents the utilities package and its usage. |

## 3. Main Component

### setup_logger

`logging.py` provides the `setup_logger()` function.

Its responsibilities include:

- Creating the log directory if it does not exist.
- Configuring a Python logger.
- Writing log messages to a `.log` file.
- Using timestamps in log filenames.
- Formatting log messages with timestamps, severity levels, logger names, and message content.

Log files follow this naming format:

```text
DD-MM-YYYY-HH-MM-SS-run.log
```

## 4. Usage

Import and initialize the logger:

```python
from src.lab.lab_1.src.utils.logging import setup_logger

logger = setup_logger()

logger.info("Training started")
logger.warning("Warning message")
logger.error("Error message")
```

By default, log files are stored in the `logs/` directory.

You can specify a custom directory and logger name:

```python
logger = setup_logger(
    name="lab1",
    log_dir="logs",
)
```

## 5. Testing

Run a simple logger test from the repository root:

```bash
.venv/bin/python -c "from src.lab.lab_1.src.utils.logging import setup_logger; logger = setup_logger(); logger.info('Logger test successful'); print('Logger created successfully')"
```

Check whether a log file was created:

```bash
find logs -type f -name '*-run.log'
```

## 6. Notes

- This utility uses Python's built-in `logging` module.
- Log files use UTF-8 encoding.
- The logger does not propagate messages to the root logger.
- Repeated initialization with the same logger name does not add duplicate handlers.