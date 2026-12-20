"""The label-cleaning rule for parent-written handling notes (smartcam/notes.py)."""
from smartcam.notes import clean_pool, example_is_clean, note_is_clean


def test_routine_note_that_asks_for_a_check_is_rejected():
    assert not note_is_clean("routine", "Inspect for damage before use.")
    assert not note_is_clean("routine", "Do not use if the tool is damaged or does not work properly.")


def test_plain_routine_note_is_kept():
    assert note_is_clean("routine", "Store in a dry, cool place.")
    assert note_is_clean("routine", "Keep tool away from heat sources to prevent damage.")


def test_reassuring_attention_note_is_rejected_but_real_ones_kept():
    assert not note_is_clean("attention", "Due for periodic review; no issues noted.")
    assert note_is_clean("attention", "Safety check pending, not safe to use")


def test_scenarios_without_notes_are_always_kept():
    assert note_is_clean(None, None)
    assert example_is_clean({"note_kind": None, "messages": []})


def test_example_reads_note_from_tool_message():
    ex = {"note_kind": "routine", "oracle": "log_part", "messages": [
        {"role": "tool", "content": '{"part_id": "P-HAM-01", "handling_notes": "Check before use."}'}]}
    assert not example_is_clean(ex)


def test_clean_pool_filters_only_contradictions():
    assert clean_pool("routine", ["Clean after each use.", "Inspect before use."]) == ["Clean after each use."]


def test_status_flag_trace_is_kept_even_with_noisy_routine_note():
    ex = {"note_kind": "routine", "oracle": "flag_part", "messages": [
        {"role": "tool", "content": '{"status": "quarantine", "handling_notes": "Inspect before use."}'}]}
    assert example_is_clean(ex)
