import pytest

from s1local.data.serialize import SerializationError, serialize_state


def test_key_order_does_not_change_the_string():
    left = serialize_state({"b": 1, "a": 1})
    right = serialize_state({"a": 1, "b": 1})
    assert left == right
    assert left == '{"a":1,"b":1}'


def test_nested_objects_are_ordered_and_arrays_keep_order():
    left = serialize_state({"z": {"b": 1, "a": 2}, "m": [1, {"d": 1, "c": 2}]})
    right = serialize_state({"m": [1, {"c": 2, "d": 1}], "z": {"a": 2, "b": 1}})
    assert left == right
    assert '"m":[1,{"c":2,"d":1}]' in left
    assert serialize_state({"a": [1, 2]}) != serialize_state({"a": [2, 1]})


def test_string_state_is_kept():
    assert serialize_state("ticket text") == "ticket text"


@pytest.mark.parametrize(
    "state",
    [{}, "", "   ", None, [], {"a": float("nan")}, {"a": float("inf")}, 3, ("a", 1)],
)
def test_empty_and_invalid_states_are_rejected(state):
    with pytest.raises(SerializationError):
        serialize_state(state)
