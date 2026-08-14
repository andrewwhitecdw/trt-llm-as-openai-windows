import sys
sys.path.insert(0, "..")

from trt_llama_api import make_resData_stream


def test_make_resData_stream_chat():
    data = {
        "content": "hello",
        "stop": True,
        "stopped": True,
    }
    res = make_resData_stream(data, chat=True)
    assert res["object"] == "chat.completion.chunk"
    assert res["choices"][0]["delta"]["content"] == "hello"
    assert res["choices"][0]["finish_reason"] == "stop"


def test_make_resData_stream_non_chat():
    data = {
        "content": "world",
        "stop": True,
        "stopped": False,
    }
    res = make_resData_stream(data, chat=False)
    assert res["object"] == "text_completion.chunk"
    assert res["choices"][0]["text"] == "world"
    assert res["choices"][0]["finish_reason"] == "length"
