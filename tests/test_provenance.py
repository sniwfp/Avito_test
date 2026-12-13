from avito_i2i.provenance import digest


def test_model_change_invalidates_scores(tmp_path):
    model = tmp_path / 'model'
    scores = tmp_path / 'scores'
    model.write_bytes(b'one')
    scores.write_bytes(b'same')
    first = digest([model, scores])
    assert first == digest([scores, model])
    model.write_bytes(b'two')
    assert digest([model, scores]) != first
