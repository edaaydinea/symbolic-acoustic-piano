import pytest
from main import build_parser


def test_main_help_lists_all_studio_workflows(capsys):
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for cmd in ("inspect", "render", "master", "humanize", "compose", "resynthesize", "baseline-demo", "compose-v3"):
        assert cmd in out


def test_main_requires_a_command():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])