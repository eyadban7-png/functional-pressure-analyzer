"""The wish for full speed. Needs Windows, but not ArcGIS."""
import pytest

from fpa import windows

now = windows._throttling


@pytest.mark.skipif(now() is None, reason='this Windows cannot be asked')
@pytest.mark.parametrize('control, state, during', [(0, 0, (1, 0)), (1, 1, (1, 1)), (1, 0, (1, 0))])
def test_the_wish_for_full_speed_ends_with_the_run_and_a_choice_of_the_user_stays(control, state, during):
    before = now()
    try:
        assert now(control, state)
        with pytest.raises(ZeroDivisionError):
            with windows.full_speed():
                assert (now().control, now().state) == during
                1 / 0
        assert (now().control, now().state) == (control, state)
    finally:
        now(before.control, before.state)


class NoCalls(object):
    """A library of Windows that does not have the calls yet."""

    def __init__(self, name):
        pass


def no_library(name):
    raise OSError(name)


@pytest.mark.parametrize('library', [NoCalls, no_library])
def test_a_windows_that_does_not_know_the_wish_goes_on_as_before(monkeypatch, library):
    monkeypatch.setattr(windows.ctypes, 'WinDLL', library, raising=False)
    with windows.full_speed():
        assert now() is None
