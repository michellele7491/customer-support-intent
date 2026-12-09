"""Export the selected classifier to ONNX, check logit parity with PyTorch and compare FP32/INT8 CPU latency."""
import argparse, hashlib, inspect, json, math, platform, statistics, time
from pathlib import Path

NAMES = ['input_ids', 'attention_mask', 'token_type_ids']
BACKENDS = ['pytorch_fp32', 'onnx_fp32', 'onnx_int8']


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def nearest_rank(values, q):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def load_sets(root):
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
        challenge.append({'id': row['id'], 'text': row['text'], 'label': row['reviewed_intents'][0] if single else None})
    return {'validation': validation, 'challenge_v1': challenge}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / 'configs/onnx_v1.json').read_text())
    run = args.run_root / cfg['source_run']
    out = args.run_root / cfg['run_id']

    done = json.loads((run / 'COMPLETE.json').read_text())
    assert done['complete'] and not done['smoke']
    assert done['artifacts']['model.safetensors'] == cfg['model_sha256'], 'Source run is not the selected classifier'
    print('Verifying source model files...', flush=True)
    for name, digest in done['artifacts'].items():
        assert sha(run / 'model' / name) == digest, f'Artifact mismatch: {name}'

    spec = {'config': cfg, 'script_sha256': sha(Path(__file__)), 'source_artifacts': done['artifacts']}
    if (out / 'COMPLETE.json').exists():
        assert json.loads((out / 'spec.json').read_text()) == spec, 'Existing export uses a different specification'
        print('Export already complete; reuse results in', out, flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    dump(out / 'spec.json', spec)
    sets = load_sets(root)

    import numpy as np
    import onnx, onnxruntime as ort, torch, transformers
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    threads = cfg['cpu_threads']
    torch.set_num_threads(threads)
    model_dir = run / 'model'
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    reference = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).eval()
    labels = [reference.config.id2label[i] for i in range(reference.config.num_labels)]

    # Export from an eager-attention copy; parity is measured against the model exactly as the API loads it.
    export_model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, attn_implementation='eager').eval()

    class LogitsOnly(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.model(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids).logits

    sample = tok(['Where is my order?', 'Please help me request a refund for the broken charger.'],
                 padding=True, return_tensors='pt')
    axes = {name: {0: 'batch', 1: 'sequence'} for name in NAMES}
    axes['logits'] = {0: 'batch'}
    options = dict(input_names=NAMES, output_names=['logits'], dynamic_axes=axes,
                   opset_version=cfg['opset'], do_constant_folding=True)
    has_dynamo_flag = 'dynamo' in inspect.signature(torch.onnx.export).parameters
    fp32_path, int8_path = out / 'model_fp32.onnx', out / 'model_int8.onnx'
    print('Exporting ONNX FP32...', flush=True)
    start = time.perf_counter()
    exporter = 'torchscript'
    try:
        with torch.no_grad():
            torch.onnx.export(LogitsOnly(export_model), tuple(sample[n] for n in NAMES), str(fp32_path),
                              **options, **({'dynamo': False} if has_dynamo_flag else {}))
    except Exception as exc:
        if not has_dynamo_flag:
            raise
        print(f'TorchScript exporter failed ({type(exc).__name__}: {exc}); retrying with dynamo exporter.', flush=True)
        exporter = 'dynamo'
        with torch.no_grad():
            torch.onnx.export(LogitsOnly(export_model), tuple(sample[n] for n in NAMES), str(fp32_path),
                              **options, dynamo=True, external_data=False)
    onnx.checker.check_model(str(fp32_path))
    export_seconds = time.perf_counter() - start
    print('Quantizing to dynamic INT8...', flush=True)
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = threads
    session_options.inter_op_num_threads = 1
    sessions = {
        'onnx_fp32': ort.InferenceSession(str(fp32_path), session_options, providers=['CPUExecutionProvider']),
        'onnx_int8': ort.InferenceSession(str(int8_path), session_options, providers=['CPUExecutionProvider']),
    }

    def logits(backend, texts):
        kwargs = dict(padding=True, truncation=True, max_length=cfg['max_length'])
        if backend == 'pytorch_fp32':
            enc = tok(texts, return_tensors='pt', **kwargs)
            with torch.inference_mode():
                return reference(**{n: enc[n] for n in NAMES}).logits.numpy()
        enc = tok(texts, return_tensors='np', **kwargs)
        return sessions[backend].run(['logits'], {n: enc[n].astype(np.int64) for n in NAMES})[0]

    parity = {}
    size = cfg['parity_batch_size']
    for set_name, rows in sets.items():
        print(f'Parity on {set_name} ({len(rows)} texts)...', flush=True)
        texts = [r['text'] for r in rows]
        outputs = {b: np.concatenate([logits(b, texts[i:i + size]) for i in range(0, len(texts), size)])
                   for b in BACKENDS}
        ref = outputs['pytorch_fp32']
        ref_pred = ref.argmax(1)
        entry = {'n': len(rows)}
        for backend in ['onnx_fp32', 'onnx_int8']:
            diff = np.abs(outputs[backend] - ref)
            pred = outputs[backend].argmax(1)
            changed = np.where(pred != ref_pred)[0]
            entry[backend] = {
                'max_abs_logit_diff': float(diff.max()),
                'mean_abs_logit_diff': float(diff.mean()),
                'argmax_agreement': float((pred == ref_pred).mean()),
                'prediction_changes': [{'id': rows[i]['id'], 'pytorch': labels[ref_pred[i]],
                                        backend: labels[pred[i]]} for i in changed],
            }
        scored = [i for i, r in enumerate(rows) if r.get('label')]
        truth = [rows[i]['label'] for i in scored]
        entry['scored_n'] = len(scored)
        entry['quality'] = {}
        for backend in BACKENDS:
            pred = [labels[j] for j in outputs[backend][scored].argmax(1)]
            entry['quality'][backend] = {
                'correct': sum(p == t for p, t in zip(pred, truth)),
                'accuracy': accuracy_score(truth, pred),
                'macro_f1': f1_score(truth, pred, labels=labels, average='macro', zero_division=0),
            }
        parity[set_name] = entry

    print('Benchmarking single-request CPU latency...', flush=True)
    bench_cfg = cfg['benchmark']
    texts = bench_cfg['texts']
    latency = {}
    for backend in BACKENDS:
        for i in range(bench_cfg['warmup_requests']):
            logits(backend, [texts[i % len(texts)]])
        values = []
        for i in range(bench_cfg['measured_requests']):
            start = time.perf_counter()
            logits(backend, [texts[i % len(texts)]])
            values.append((time.perf_counter() - start) * 1000)
        latency[backend] = {'p50_ms': statistics.median(values), 'p95_ms_nearest_rank': nearest_rank(values, 0.95),
                            'mean_ms': statistics.fmean(values), 'measurements_ms': values}

    mib = 2 ** 20
    sizes = {'pytorch_fp32': (model_dir / 'model.safetensors').stat().st_size / mib,
             'onnx_fp32': fp32_path.stat().st_size / mib,
             'onnx_int8': int8_path.stat().st_size / mib}

    acc = cfg['acceptance']
    fp32_agreement = min(parity[s]['onnx_fp32']['argmax_agreement'] for s in parity)
    fp32_diff = max(parity[s]['onnx_fp32']['max_abs_logit_diff'] for s in parity)
    val = parity['validation']
    f1_drop = val['quality']['pytorch_fp32']['macro_f1'] - val['quality']['onnx_int8']['macro_f1']
    checks = {
        'onnx_fp32_max_abs_logit_diff': {'value': fp32_diff, 'limit': acc['onnx_fp32_max_abs_logit_diff'],
                                         'passed': fp32_diff <= acc['onnx_fp32_max_abs_logit_diff']},
        'onnx_fp32_argmax_agreement': {'value': fp32_agreement, 'limit': acc['onnx_fp32_min_argmax_agreement'],
                                       'passed': fp32_agreement >= acc['onnx_fp32_min_argmax_agreement']},
        'onnx_int8_validation_argmax_agreement': {
            'value': val['onnx_int8']['argmax_agreement'], 'limit': acc['onnx_int8_min_argmax_agreement'],
            'passed': val['onnx_int8']['argmax_agreement'] >= acc['onnx_int8_min_argmax_agreement']},
        'onnx_int8_validation_macro_f1_drop': {'value': f1_drop, 'limit': acc['onnx_int8_max_validation_macro_f1_drop'],
                                               'passed': f1_drop <= acc['onnx_int8_max_validation_macro_f1_drop']},
    }
    metrics = {'labels': labels, 'export_seconds': export_seconds, 'size_mib': sizes,
               'parity': parity, 'latency': latency, 'acceptance': checks}
    dump(out / 'metrics.json', metrics)
    dump(out / 'environment.json', {
        'python': platform.python_version(), 'torch': torch.__version__, 'transformers': transformers.__version__,
        'onnx': onnx.__version__, 'onnxruntime': ort.__version__, 'processor': platform.processor(),
        'machine': platform.machine(), 'cpu_threads': threads, 'opset': cfg['opset'], 'exporter': exporter})
    files = {f.name: sha(f) for f in out.iterdir() if f.is_file() and f.name != 'COMPLETE.json'}
    dump(out / 'COMPLETE.json', {'complete': True, 'files': files})

    summary = {b: {'size_mib': round(sizes[b], 1), 'p50_ms': round(latency[b]['p50_ms'], 2),
                   'p95_ms': round(latency[b]['p95_ms_nearest_rank'], 2),
                   'validation_macro_f1': round(val['quality'][b]['macro_f1'], 5),
                   'challenge_correct': parity['challenge_v1']['quality'][b]['correct']} for b in BACKENDS}
    print(json.dumps({'summary': summary, 'acceptance': {k: v['passed'] for k, v in checks.items()}}, indent=2), flush=True)


if __name__ == '__main__':
    main()
