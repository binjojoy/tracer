"""Smoke tests for package metadata and CLI entrypoint."""

from __future__ import annotations

import unittest

from tracer import __version__
from tracer.cli.main import check_environment, main


class SmokeTests(unittest.TestCase):
    """Basic sanity checks for the tracer package."""

    def test_version_is_defined(self) -> None:
        """Package exposes a semantic version string."""
        self.assertEqual(__version__, "0.1.0")

    def test_check_environment_reports_expected_keys(self) -> None:
        """Environment check returns runtime metadata and package maps."""
        info = check_environment()
        self.assertEqual(info["tracer_version"], __version__)
        self.assertIsInstance(info["core_packages"], dict)
        self.assertIsInstance(info["vision_packages"], dict)

    def test_cli_no_args_prints_help_and_returns_zero(self) -> None:
        """Running CLI with no subcommand succeeds cleanly."""
        self.assertEqual(main([]), 0)

    def test_cli_doctor_returns_zero_when_core_packages_present(self) -> None:
        """Doctor subcommand returns 0 when all core packages are importable."""
        info = check_environment()
        all_core_ok = all(info["core_packages"].values())
        expected = 0 if all_core_ok else 1
        self.assertEqual(main(["doctor"]), expected)


if __name__ == "__main__":
    unittest.main()
