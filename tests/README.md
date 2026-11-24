# Tests

- One test file per module, written by that module's owner: `tests/test_<module>.py`
  (e.g. `test_grabcut_segmentation.py`). Nobody shares a test file, so there are no merge conflicts.
- Test against `tests/fixtures/` so you never need someone else's module to be finished.
- Run: `pytest`
