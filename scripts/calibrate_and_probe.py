"""Temperature-scale the selected classifier on validation, measure calibration and out-of-scope separation,
and probe robustness to real order numbers instead of Bitext placeholders. The test split is not read."""
import argparse, hashlib, json, platform
from collections import Counter
from pathlib import Path

import numpy as np


# ---------- calibration maths (numpy only; unit-tested without the model) ----------

def softmax(logits, temperature=1.0):
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits, labels, temperature=1.0):
    p = softmax(logits, temperature)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1.0))))


def fit_temperature(logits, labels, lo=0.05, hi=20.0, points=400):
    """Grid search on a log scale, then golden-section refinement around the best grid point."""
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), points))
    losses = [nll(logits, labels, t) for t in grid]
    i = int(np.argmin(losses))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    g = (5 ** 0.5 - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    for _ in range(60):
        if nll(logits, labels, c) < nll(logits, labels, d):
            b = d
        else:
            a = c
        c, d = b - g * (b - a), a + g * (b - a)
    return float((a + b) / 2)


def ece(probs, labels, bins=15):
    """Expected calibration error with equal-width confidence bins; also returns the reliability table."""
    probs = np.asarray(probs)
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    correct = (pred == np.asarray(labels)).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total, table = 0.0, []
    for k in range(bins):
        mask = (conf > edges[k]) & (conf <= edges[k + 1]) if k else (conf >= 0) & (conf <= edges[1])
        if mask.any():
            gap = abs(correct[mask].mean() - conf[mask].mean())
            total += mask.mean() * gap
            table.append({'bin': [round(edges[k], 3), round(edges[k + 1], 3)], 'n': int(mask.sum()),
                          'accuracy': float(correct[mask].mean()), 'confidence': float(conf[mask].mean())})
    return float(total), table


def auroc(positive, negative):
    """Probability that a random positive scores higher than a random negative (ties count half)."""
    pos, neg = np.asarray(positive, float), np.asarray(negative, float)
    if not len(pos) or not len(neg):
        return None
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


# ---------- data and model ----------

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def load_sets(root, cfg):
    hashes = json.loads((root / 'data/processed/split_hashes.json').read_text())
    validation_path = root / 'data/processed/validation.jsonl'
    assert sha(validation_path) == hashes['validation.jsonl'], 'Validation split hash mismatch'
    validation = [json.loads(line) for line in validation_path.read_text().splitlines()]
    folder = root / 'data/evaluation_v1'
    manifest = json.loads((folder / 'accepted_manifest_v1.json').read_text())
    labels_path = folder / manifest['labels_file']
    assert sha(labels_path) == manifest['sha256'], 'Challenge label hash mismatch'
    challenge = []
    for row in json.loads(labels_path.read_text())['rows']:
        single = row['reviewed_action'] == 'classify' and len(row['reviewed_intents']) == 1
        challenge.append({'id': row['id'], 'text': row['text'], 'slice': row['slice'],
                          'label': row['reviewed_intents'][0] if single else None})
    probe_path = root / cfg['placeholder_probe']['file']
    probes = [json.loads(line) for line in probe_path.read_text().splitlines()]
    return {'validation': validation, 'challenge_v1': challenge, 'probe': probes}, sha(probe_path)


def summarise(name, logits, labels, temperature, index, bins):
    idx = np.array([index[label] for label in labels])
    raw, cal = softmax(logits), softmax(logits, temperature)
    out = {'n': len(labels), 'accuracy': float((raw.argmax(1) == idx).mean())}
    for tag, probs, t in [('before', raw, 1.0), ('after', cal, temperature)]:
        value, table = ece(probs, idx, bins)
        out[tag] = {'ece': value, 'nll': nll(logits, idx, t), 'mean_confidence': float(probs.max(1).mean()),
                    'reliability': table}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg_path = root / 'configs/calibration_v1.json'
    cfg = json.loads(cfg_path.read_text())
    run, out = args.run_root / cfg['source_run'], args.run_root / cfg['run_id']

    done = json.loads((run / 'COMPLETE.json').read_text())
    assert done['complete'] and not done['smoke']
    assert done['artifacts']['model.safetensors'] == cfg['model_sha256'], 'Source run is not the selected classifier'
    print('Verifying source model files...', flush=True)
    for name, digest in done['artifacts'].items():
        assert sha(run / 'model' / name) == digest, f'Artifact mismatch: {name}'

    sets, probe_sha = load_sets(root, cfg)
    spec = {'config': cfg, 'config_sha256': sha(cfg_path), 'script_sha256': sha(Path(__file__)),
            'probe_sha256': probe_sha, 'source_artifacts': done['artifacts']}
    if (out / 'COMPLETE.json').exists():
        assert json.loads((out / 'spec.json').read_text()) == spec, 'Existing run uses a different specification'
        print('Already complete; reuse results in', out, flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    dump(out / 'spec.json', spec)

    import torch, transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(run / 'model', local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(run / 'model', local_files_only=True).to(device).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    index = {label: i for i, label in enumerate(labels)}

    def logits_for(texts):
        chunks = []
        for start in range(0, len(texts), cfg['batch_size']):
            enc = tok(texts[start:start + cfg['batch_size']], padding=True, truncation=True,
                      max_length=cfg['max_length'], return_tensors='pt').to(device)
            with torch.inference_mode():
                chunks.append(model(**enc).logits.float().cpu().numpy())
        return np.concatenate(chunks)

    print('Scoring validation, challenge and probe...', flush=True)
    logits = {name: logits_for([r['text'] for r in rows]) for name, rows in sets.items()}

    # 1. Temperature scaling, fitted on validation only.
    val_labels = [r['label'] for r in sets['validation']]
    search = cfg['calibration']['temperature_search']
    temperature = fit_temperature(logits['validation'], np.array([index[l] for l in val_labels]),
                                  search['min'], search['max'], search['grid_points'])
    bins = cfg['calibration']['ece_bins']
    challenge = sets['challenge_v1']
    single = [i for i, r in enumerate(challenge) if r['label']]
    calibration = {
        'temperature': temperature,
        'validation': summarise('validation', logits['validation'], val_labels, temperature, index, bins),
        'challenge_v1_single': summarise('challenge', logits['challenge_v1'][single],
                                         [challenge[i]['label'] for i in single], temperature, index, bins),
    }

    # 2. Out-of-scope separation by maximum softmax probability.
    groups = {'in_scope': single,
              'out_of_scope': [i for i, r in enumerate(challenge) if r['slice'] in ('ambiguous', 'out_of_scope')],
              'multiple_intents': [i for i, r in enumerate(challenge) if r['slice'] == 'multiple']}
    ood = {'counts': {k: len(v) for k, v in groups.items()}}
    for tag, t in [('before', 1.0), ('after', temperature)]:
        conf = softmax(logits['challenge_v1'], t).max(1)
        entry = {'auroc_in_vs_out_of_scope': auroc(conf[groups['in_scope']], conf[groups['out_of_scope']]),
                 'mean_confidence': {k: float(conf[v].mean()) for k, v in groups.items()}, 'thresholds': {}}
        for tau in cfg['out_of_scope']['thresholds_reported']:
            entry['thresholds'][str(tau)] = {k: int((conf[v] >= tau).sum()) for k, v in groups.items()}
        ood[tag] = entry

    # 3. Placeholder probe: does a real order number change the prediction?
    probes = sets['probe']
    probs = softmax(logits['probe'])
    rows = [{'id': r['id'], 'pair': r['pair'], 'variant': r['variant'], 'text': r['text'], 'label': r['label'],
             'predicted': labels[int(probs[i].argmax())], 'score': float(probs[i].max())} for i, r in enumerate(probes)]
    by_pair = {}
    for r in rows:
        by_pair.setdefault(r['pair'], {})[r['variant']] = r
    reference = cfg['placeholder_probe']['reference_variant']
    probe = {'n_pairs': len(by_pair), 'variants': {}}
    for variant in cfg['placeholder_probe']['variants']:
        chosen = [p[variant] for p in by_pair.values()]
        probe['variants'][variant] = {
            'correct': sum(r['predicted'] == r['label'] for r in chosen),
            'agree_with_placeholder': sum(r['predicted'] == by_pair[r['pair']][reference]['predicted'] for r in chosen),
            'mean_score': float(np.mean([r['score'] for r in chosen])),
            'changed': [{'pair': r['pair'], 'text': r['text'], 'label': r['label'], 'predicted': r['predicted'],
                         'placeholder_predicted': by_pair[r['pair']][reference]['predicted']}
                        for r in chosen if r['predicted'] != by_pair[r['pair']][reference]['predicted']],
        }

    metrics = {'labels': labels, 'calibration': calibration, 'out_of_scope': ood, 'placeholder_probe': probe,
               'test_accessed': False}
    dump(out / 'metrics.json', metrics)
    with (out / 'probe_predictions.jsonl').open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    dump(out / 'environment.json', {'python': platform.python_version(), 'torch': torch.__version__,
                                    'transformers': transformers.__version__, 'numpy': np.__version__,
                                    'device': device, 'machine': platform.machine()})
    files = {f.name: sha(f) for f in out.iterdir() if f.is_file() and f.name != 'COMPLETE.json'}
    dump(out / 'COMPLETE.json', {'complete': True, 'files': files})

    v, c = calibration['validation'], calibration['challenge_v1_single']
    print(json.dumps({
        'temperature': round(temperature, 4),
        'ece_validation': [round(v['before']['ece'], 4), round(v['after']['ece'], 4)],
        'ece_challenge': [round(c['before']['ece'], 4), round(c['after']['ece'], 4)],
        'auroc_in_vs_out': [ood['before']['auroc_in_vs_out_of_scope'], ood['after']['auroc_in_vs_out_of_scope']],
        'probe': {k: {'correct': x['correct'], 'agree': x['agree_with_placeholder']} for k, x in probe['variants'].items()},
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
