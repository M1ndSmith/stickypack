"""Pytest config.

CI sets PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 so globally installed ROS pytest
plugins (launch, launch_testing) cannot hijack collection. Local runs that
hit those plugins should use the same env var; it is not shipped as
machine-specific ``-p no:`` flags in pyproject.toml.
"""

from __future__ import annotations
