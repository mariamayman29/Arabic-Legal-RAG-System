import asyncio

from legal_rag.utils.redaction import redact_pii, redact_stream

async def _stream(pieces):
    for p in pieces:
        yield p

def _run(pieces):
    async def collect():
        return [out async for out in redact_stream(_stream(pieces))]

    return "".join(asyncio.run(collect()))

def test_email_split_across_chunks_is_redacted():
    result = _run(["contact ahmed@ma", "il.com now"])
    assert "[REDACTED EMAIL]" in result
    assert "ahmed" not in result
    assert result.endswith("now")

def test_phone_split_across_chunks_is_redacted():
    result = _run(["call 0101", "2345678 please"])
    assert "[REDACTED PHONE]" in result
    assert "0101" not in result

def test_pii_in_final_unfinished_word_is_redacted():
    assert _run(["write to a@b.com"]) == "write to [REDACTED EMAIL]"

def test_stream_matches_non_streaming_result():
    text = "mail me at x.y@z.org or call 01012345678 today"
    pieces = [text[i : i + 3] for i in range(0, len(text), 3)]
    assert _run(pieces) == redact_pii(text)