from medrag.ingest.chunking import chunk_sections, approx_tokens

META = {"doc_id": "t:1", "source": "Test"}
LONG = " ".join(f"Sentence number {i} talks about blood pressure and the heart." for i in range(200))


def test_header_and_metadata():
    ch = chunk_sections("Hypertension", [{"heading": "Summary", "text": "Short text. Another sentence."}], META)
    assert len(ch) == 1
    assert ch[0].text.startswith("[Test] Hypertension > Summary")
    assert ch[0].meta["title"] == "Hypertension"


def test_long_text_is_split_within_budget():
    ch = chunk_sections("X", [{"heading": "Summary", "text": LONG}], META, max_tok=350)
    assert len(ch) > 1
    assert all(approx_tokens(c.text) < 350 + 40 for c in ch)


def test_ids_are_deterministic_and_unique():
    a = chunk_sections("X", [{"heading": "S", "text": LONG}], META)
    b = chunk_sections("X", [{"heading": "S", "text": LONG}], META)
    assert [c.meta["point_id"] for c in a] == [c.meta["point_id"] for c in b]
    assert len({c.meta["point_id"] for c in a}) == len(a)


def test_bullets_are_kept_as_units():
    ch = chunk_sections("X", [{"heading": "S", "text": "Symptoms:\n- fever\n- cough"}], META)
    assert "- fever" in ch[0].text and "- cough" in ch[0].text
