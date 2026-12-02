"""Clasificador supervisado del mismo dominio educativo del Avance 1."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import sklearn
from nltk.stem.snowball import SnowballStemmer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .chatbot import RuleBasedChatbot, normalize

# Lista explícita y acotada, sin descargas de corpus. Se conserva «no».
STOPWORDS = frozenset('a al algo ante bajo con cual cuales de del desde donde el ella en entre es esa ese esta este esto la las lo los me mi mis o para por que quien se su sus te ti tu tus un una unos unas y como'.split())
STEMMER = SnowballStemmer('spanish')
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / 'data' / 'intenciones.csv'


def preprocess(text: str) -> list[str]:
    """Normalizar -> tokenizar -> quitar stopwords -> stemming español."""
    tokens = wordpunct_tokenize(normalize(text))
    return [STEMMER.stem(t) for t in tokens if t.isalpha() and t not in STOPWORDS]


def trace(text: str) -> dict:
    tokens = wordpunct_tokenize(normalize(text))
    filtered = [t for t in tokens if t.isalpha() and t not in STOPWORDS]
    return {'original': text, 'normalizado': normalize(text), 'tokens': tokens,
            'sin_stopwords': filtered, 'stems': preprocess(text)}


def load_data(path: Path) -> list[dict]:
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('El conjunto está vacío')
    expected = {item['tag'] for item in RuleBasedChatbot().rules['intents']}
    seen_ids, seen_text = set(), set()
    for row in rows:
        key = ' '.join(preprocess(row['text']))
        if row['id'] in seen_ids or not key or key in seen_text:
            raise ValueError(f"Ejemplo vacío o duplicado tras preprocesar: {row['id']}")
        if row['split'] not in {'train', 'validation', 'test'}:
            raise ValueError('Partición inválida')
        if row['intent'] not in expected | {'fallback'}:
            raise ValueError('Etiqueta fuera de la base de conocimiento')
        if row['split'] == 'train' and row['intent'] == 'fallback':
            raise ValueError('Fallback se evalúa como rechazo, no como séptima clase entrenada')
        seen_ids.add(row['id']); seen_text.add(key)
    for split in ('train', 'validation', 'test'):
        labels = {r['intent'] for r in rows if r['split'] == split}
        if not expected <= labels:
            raise ValueError(f'Faltan intenciones en {split}')
    return rows


@dataclass
class Prediction:
    intent: str
    candidate: str
    probability: float
    reason: str


class TextChatbot:
    def __init__(self, pipeline: Pipeline, threshold: float):
        self.pipeline = pipeline
        self.threshold = threshold
        self.rules = RuleBasedChatbot(seed=7).rules

    def classify(self, text: str) -> Prediction:
        vector = self.pipeline.named_steps['tfidf'].transform([text])
        if vector.nnz == 0:
            return Prediction('fallback', 'fallback', 0.0, 'sin_vocabulario_conocido')
        probabilities = self.pipeline.named_steps['nb'].predict_proba(vector)[0]
        best = int(np.argmax(probabilities))
        candidate = str(self.pipeline.classes_[best])
        score = float(probabilities[best])
        # Puntaje de NB, no probabilidad calibrada de acierto ni detector OOD fiable.
        accepted = score >= self.threshold
        return Prediction(candidate if accepted else 'fallback', candidate, score,
                          'aceptada' if accepted else 'puntaje_bajo')

    def respond(self, text: str) -> str:
        prediction = self.classify(text)
        if prediction.intent == 'fallback':
            return 'No puedo clasificar esa consulta con suficiente respaldo. Pregunta por objetivo, alcance, tecnologías, arquitectura o pruebas del avance.'
        return next(i['responses'][0] for i in self.rules['intents'] if i['tag'] == prediction.intent)


def build_pipeline(alpha: float) -> Pipeline:
    # Todo ajuste estadístico se realiza exclusivamente sobre entrenamiento.
    return Pipeline([
        ('tfidf', TfidfVectorizer(tokenizer=preprocess, token_pattern=None,
                                 lowercase=False, ngram_range=(1, 2))),
        ('nb', MultinomialNB(alpha=alpha)),
    ])


def evaluate(y_true, y_pred, labels) -> dict:
    return {'accuracy': float(accuracy_score(y_true, y_pred)),
            'macro_f1': float(f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)),
            'classification_report': classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
            'labels': labels, 'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels).tolist()}


def train(data_path: Path = DEFAULT_DATA, output: Path = ROOT / 'reports' / 'texto') -> TextChatbot:
    rows = load_data(data_path)
    splits = {split: [r for r in rows if r['split'] == split] for split in ('train', 'validation', 'test')}
    labels = sorted({r['intent'] for r in splits['train']})
    all_labels = labels + ['fallback']
    x_train = [r['text'] for r in splits['train']]
    y_train = [r['intent'] for r in splits['train']]
    validation = splits['validation']
    candidates = []
    best = None
    for alpha in (0.5, 1.0):
        pipeline = build_pipeline(alpha).fit(x_train, y_train)
        for threshold in (0.25, 0.40, 0.55):
            bot = TextChatbot(pipeline, threshold)
            score = f1_score([r['intent'] for r in validation],
                             [bot.classify(r['text']).intent for r in validation],
                             labels=all_labels, average='macro', zero_division=0)
            candidates.append({'alpha': alpha, 'threshold': threshold, 'validation_macro_f1': float(score)})
            if best is None or score > best[0]:
                best = (score, alpha, bot)
    _, alpha, bot = best
    # La prueba no participa en selección; no se reentrena usando validación.
    test = splits['test']
    truth = [r['intent'] for r in test]
    predictions = [bot.classify(r['text']) for r in test]
    baseline = RuleBasedChatbot(seed=7)
    rule_predictions = [baseline.classify(r['text']).intent for r in test]
    in_domain = [r for r in test if r['intent'] != 'fallback']
    raw_prediction = list(bot.pipeline.predict([r['text'] for r in in_domain]))
    predicted = [p.intent for p in predictions]
    ood_indexes = [i for i, r in enumerate(test) if r['intent'] == 'fallback']
    known_indexes = [i for i, r in enumerate(test) if r['intent'] != 'fallback']
    metrics = {
        'dataset_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
        'origin': 'Ejemplos sintéticos redactados con IA; no conversaciones reales. Requieren revisión del estudiante.',
        'split_counts': {s: dict(Counter(r['intent'] for r in items)) for s,items in splits.items()},
        'selection': {'alpha': alpha, 'threshold': bot.threshold, 'candidates': candidates},
        'rules_test': evaluate(truth, rule_predictions, all_labels),
        'nb_closed_set_test': evaluate([r['intent'] for r in in_domain], raw_prediction, labels),
        'nb_with_rejection_test': evaluate(truth, predicted, all_labels),
        'ood_rejection_rate': sum(predicted[i] == 'fallback' for i in ood_indexes) / len(ood_indexes) if ood_indexes else None,
        'in_domain_coverage': sum(predicted[i] != 'fallback' for i in known_indexes) / len(known_indexes),
        'limitations': ['Muestra pequeña y sintética con estilo compartido entre particiones; no prueba generalización real.',
                        'El puntaje de NB no está calibrado. Una consulta ajena con palabras conocidas puede ser aceptada.',
                        'Una intención bien clasificada no garantiza que la respuesta fija resuelva la consulta.',
                        'La base de respuestas del Avance 1 debe ampliarse para contestar todas las paráfrasis del conjunto.',
                        'Validación pequeña; hace falta una evaluación independiente con preguntas reales nuevas.'],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output/'metricas.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    joblib.dump(bot, output/'modelo_texto.joblib')
    with (output/'predicciones_test.csv').open('w', encoding='utf-8',newline='') as f:
        fields = ['id','text','expected','rules','nb_raw','nb_final','nb_probability','reason','response','correct']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row,p,rule in zip(test,predictions,rule_predictions):
            writer.writerow(dict(id=row['id'],text=row['text'],expected=row['intent'],rules=rule,
                                 nb_raw=p.candidate,nb_final=p.intent,nb_probability=round(p.probability,6),
                                 reason=p.reason,response=bot.respond(row['text']),correct=p.intent==row['intent']))
    (output/'preprocesamiento.json').write_text(json.dumps([trace(r['text']) for r in test[:6]],ensure_ascii=False,indent=2),encoding='utf-8')
    versions={'python':platform.python_version(),'scikit-learn':sklearn.__version__,'numpy':np.__version__}
    (output/'entorno.json').write_text(json.dumps(versions,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax=plt.subplots(figsize=(9,7))
    ConfusionMatrixDisplay(confusion_matrix(truth,predicted,labels=all_labels),display_labels=all_labels).plot(ax=ax,cmap='Blues',colorbar=False,xticks_rotation=45)
    ax.set_title('Texto: Naive Bayes con rechazo | prueba sintética (30 consultas)')
    fig.tight_layout();fig.savefig(output/'matriz_confusion.png',dpi=160);plt.close(fig)
    print(json.dumps({k: {'accuracy':v['accuracy'],'macro_f1':v['macro_f1']} for k,v in metrics.items() if k.endswith('_test')},ensure_ascii=False,indent=2))
    print(f'Alpha: {alpha}; umbral: {bot.threshold}; resultados: {output}')
    return bot


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DEFAULT_DATA)
    parser.add_argument('--output',type=Path,default=ROOT/'reports'/'texto')
    parser.add_argument('--ask',help='Consulta opcional después de entrenar')
    args=parser.parse_args()
    bot=train(args.data,args.output)
    if args.ask:
        print(bot.classify(args.ask))
        print(bot.respond(args.ask))


if __name__ == '__main__':
    # Usar el módulo canónico mantiene el modelo joblib cargable en otro proceso.
    from asistente.text_classifier import main as cli_main
    cli_main()
