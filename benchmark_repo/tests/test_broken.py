"""Pre-existing failing test acting as baseline control."""


def test_pre_existing_baseline_failure():
    """This test was broken prior to migration and must be ignored during verification."""
    assert False, "Intentional baseline failure: should be preserved and ignored"
