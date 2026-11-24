from medrag.eval.metrics import norm, ranked_titles, rank_of_first_hit


def test_norm():
    assert norm("  Diabetes   Type 2 ") == "diabetes type 2"


def test_ranked_titles_dedupes_in_order():
    res = [{"title": "A"}, {"title": "a "}, {"title": "B"}]
    assert ranked_titles(res) == ["a", "b"]


def test_rank_of_first_hit():
    assert rank_of_first_hit(["x", "diabetes type 2"], ["Diabetes Type 2"]) == 2
    assert rank_of_first_hit(["x", "y"], ["Z"]) is None
    assert rank_of_first_hit(["x"] * 8 + ["z"], ["z"], k=8) is None
