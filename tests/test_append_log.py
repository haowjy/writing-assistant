import pytest

from writing_assistant.append_log import append_jsonl_record, read_records


@pytest.mark.parametrize("tail", [b'{"x":', b'{"x":"\xe2\x82', br'{"x":"\u732b', b'{"x":tru', b'{"x":1e-'])
def test_recover_only_incomplete_tail(tmp_path, tail):
    path = tmp_path / "log"
    first = b'{"x":1}\n'
    path.write_bytes(first + tail)
    assert list(read_records(path, repair=False)) == [(1, {"x": 1})]
    assert path.read_bytes() == first + tail
    assert list(read_records(path)) == [(1, {"x": 1})]
    assert path.read_bytes() == first
    append_jsonl_record(path, {"x": "猫"})
    assert list(read_records(path)) == [(1, {"x": 1}), (2, {"x": "猫"})]


def test_preserve_complete_unterminated_record_without_schema_keys(tmp_path):
    path = tmp_path / "log"
    path.write_bytes(b'{}')
    assert list(read_records(path)) == [(1, {})]
    append_jsonl_record(path, {"x": 1})
    assert list(read_records(path)) == [(1, {}), (2, {"x": 1})]


@pytest.mark.parametrize("bad", [b'{"x":\n{}', b'"\xff"\n{}', b'{"x":\n', b'{"x":!}', b'"\xff'])
def test_reject_corruption_without_writing(tmp_path, bad):
    path = tmp_path / "log"
    data = b'{}\n' + bad
    path.write_bytes(data)
    with pytest.raises(ValueError, match="Corrupt JSONL line 2"):
        list(read_records(path))
    assert path.read_bytes() == data
