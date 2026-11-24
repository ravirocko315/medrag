from medrag.schemas import RagRequest, RagPolicy, PatientContext
from medrag.retrieval.search import build_filter


def _conds(req):
    return {(c.key, id(c)): c for c in build_filter(req).must}.values()


def _by_key(req, key):
    return [c for c in build_filter(req).must if c.key == key]


def test_superseded_and_tenant_always_present():
    req = RagRequest(request_id="1", message="x", policy=RagPolicy(tenant_id="acme"))
    sup = _by_key(req, "superseded")[0]
    ten = _by_key(req, "tenant_id")[0]
    assert sup.match.value is False
    assert set(ten.match.any) == {"global", "acme"}


def test_pediatric_filter_added_for_children():
    req = RagRequest(request_id="1", message="x", patient=PatientContext(age_years=6))
    pop = _by_key(req, "population")
    assert len(pop) == 1 and "pediatric" in pop[0].match.any


def test_no_population_filter_for_adults():
    req = RagRequest(request_id="1", message="x", patient=PatientContext(age_years=40))
    assert _by_key(req, "population") == []


def test_pregnancy_filter():
    req = RagRequest(request_id="1", message="x", patient=PatientContext(pregnant=True))
    assert "pregnancy" in _by_key(req, "population")[0].match.any


def test_tier_filter_follows_policy():
    req = RagRequest(request_id="1", message="x", policy=RagPolicy(min_evidence_tier=1))
    assert _by_key(req, "evidence_tier")[0].range.lte == 1
