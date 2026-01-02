# Contributing

We welcome contributions! Whether it's fixing bugs, adding new features, or improving documentation.

## Development Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd smgo-py
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install pytest mkdocs-material
   ```

## Running Tests

We use `pytest` for unit testing. Ensure all tests pass before submitting a PR.

```bash
pytest tests/
```

## Documentation

Documentation is built using `mkdocs`. To preview documentation locally:

```bash
mkdocs serve
```

Then open `http://127.0.0.1:8000` in your browser.

## Code Style

- Use **Type Hints** for all function arguments and return values.
- Follow **PEP 8** conventions.
- Ensure all new functions have docstrings.
