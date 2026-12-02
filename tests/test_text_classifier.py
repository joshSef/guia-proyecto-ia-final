from pathlib import Path

import joblib
import pytest

from asistente.text_classifier import DEFAULT_DATA, TextChatbot, build_pipeline, load_data, preprocess


@pytest.fixture(scope='module')
def trained():
    rows = load_data(DEFAULT_DATA)
    train = [r for r in rows if r['split'] == 'train']
    pipe = build_pipeline(0.5).fit([r['text'] for r in train], [r['intent'] for r in train])
    return TextChatbot(pipe, threshold=0.4)


def test_spanish_preprocessing_and_negation():
    assert preprocess('¡LAS PRUEBAS!') == preprocess('prueba')
    assert 'no' in preprocess('No quiero guardar datos')
    assert preprocess('   ??? 123') == []


def test_dataset_rejects_duplicate_across_splits(tmp_path):
    text = DEFAULT_DATA.read_text()
    bad = tmp_path/'bad.csv'
    # Duplicar un registro completo debe fallar antes de entrenar.
    bad.write_text(text + text.splitlines()[1] + '\n')
    with pytest.raises(ValueError, match='duplicado'):
        load_data(bad)


def test_tfidf_does_not_learn_test_vocabulary():
    pipe = build_pipeline(0.5).fit(['hola asistente', 'pruebas funcionales'], ['saludo','pruebas'])
    before = dict(pipe.named_steps['tfidf'].vocabulary_)
    pipe.predict(['xilofonozeta'])
    assert before == pipe.named_steps['tfidf'].vocabulary_
    assert pipe.named_steps['tfidf'].transform(['xilofonozeta']).nnz == 0


def test_unknown_and_empty_inputs_abstain(trained):
    for text in ('', '???', 'xilofonozeta quimerazeta'):
        assert trained.classify(text).intent == 'fallback'


def test_low_score_abstains_instead_of_forcing_response(trained):
    strict = TextChatbot(trained.pipeline, threshold=1.0)
    assert strict.classify('Hola asistente').intent == 'fallback'


def test_roundtrip_preserves_classification_and_response(trained, tmp_path):
    path = tmp_path/'model.joblib'
    joblib.dump(trained, path)
    restored = joblib.load(path)
    assert trained.classify('Para qué usamos Python') == restored.classify('Para qué usamos Python')
    assert trained.respond('Para qué usamos Python') == restored.respond('Para qué usamos Python')
