import pytest

from trt_llama_api import EOS_TOKEN, TrtLlmAPI


def _make_api():
    return object.__new__(TrtLlmAPI)


class TestRemoveExtraEosIds:
    def test_strips_trailing_eos_and_appends_one(self):
        api = _make_api()
        assert api.remove_extra_eos_ids([1, EOS_TOKEN, EOS_TOKEN]) == [1, EOS_TOKEN]

    def test_appends_eos_when_missing(self):
        api = _make_api()
        assert api.remove_extra_eos_ids([1, 3, 4]) == [1, 3, 4, EOS_TOKEN]

    def test_empty_outputs(self):
        api = _make_api()
        assert api.remove_extra_eos_ids([]) == [EOS_TOKEN]
