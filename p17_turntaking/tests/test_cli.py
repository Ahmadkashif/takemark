"""Every command can print its own help."""
from __future__ import annotations

import pytest

from p17_turntaking.__main__ import HOMES, STEPS, build_parser


@pytest.mark.parametrize("words", [[name] for name in HOMES] + [["eot", step] for step in STEPS])
def test_help_prints(words, capsys):
    with pytest.raises(SystemExit) as stop:
        build_parser().parse_args([*words, "--help"])
    assert stop.value.code == 0
    assert words[-1] in capsys.readouterr().out
