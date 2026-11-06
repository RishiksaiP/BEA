from calculator import add


def test_add_positive_numbers() -> None:
    assert add(2, 3) == 5


def test_add_negative_number() -> None:
    assert add(3, -2) == 1
