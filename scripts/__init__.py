"""Script package so ``python -m scripts.analysis.run`` can resolve imports.

Existing tests still load ``eval_e2e`` and ``eval_retrieval`` as top-level
modules after putting this directory on ``sys.path``. This file does not
change that.
"""
