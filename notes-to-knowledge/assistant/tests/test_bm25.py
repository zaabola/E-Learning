"""P1-T19: our BM25 tokenizer and sparse vectors (decision 009). No API, no Qdrant."""

from assistant.core.indexing.bm25 import fold_for_bm25, sparse_doc, sparse_query, token_index, tokenize


def test_tokenize_french_text():
    text = "L’énergie lumineuse est captée par la « chlorophylle » des thylakoïdes."
    assert tokenize(text) == ["energie", "lumineuse", "captee", "chlorophylle", "thylakoides"]


def test_tokenize_codes_formulas_and_variables():
    assert tokenize("Le code secret est ZEBRA-42.") == ["code", "secret", "zebra", "42"]
    assert tokenize("6 CO₂ + 6 H₂O → C₆H₁₂O₆") == ["6", "co2", "6", "h2o", "c6h12o6"]
    assert tokenize("l'état z_t et h_t (GRU)") == ["etat", "gru"]        # one-letter parts dropped, numbers kept
    assert tokenize("The Calvin cycle fixes carbon in the stroma") == ["calvin", "cycle", "fixes", "carbon", "stroma"]


def test_fold():
    assert fold_for_bm25("Thylakoïdes CO₂ ÉTÉ") == "thylakoides co2 ete"


def test_indices_are_stable_and_in_range(tmp_settings):
    a, b = token_index("chlorophylle"), token_index("chlorophylle")
    assert a == b and 0 <= a < int(tmp_settings.section("indexing")["bm25_hash_space"])
    assert token_index("chlorophylle") != token_index("chloroplaste")


def test_sparse_doc_saturates_term_frequency(tmp_settings):
    one = dict(zip(*sparse_doc("calvin stroma")))
    three = dict(zip(*sparse_doc("calvin calvin calvin stroma")))
    i = token_index("calvin")
    k1 = float(tmp_settings.section("indexing")["bm25_k1"])
    assert one[i] < three[i] < k1 + 1                                     # grows with tf, bounded by k1 + 1
    indices, values = sparse_doc("")
    assert indices == [] and values == []


def test_sparse_query_one_per_distinct_token():
    indices, values = sparse_query("cycle de Calvin, cycle de Calvin ?")
    assert len(indices) == 2 and values == [1.0, 1.0] and indices == sorted(indices)
