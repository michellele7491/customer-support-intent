"""Re-aggregate saved intent predictions into department routing; no model is run."""
import hashlib, json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'configs/routing_v1.json').read_text())
DEPT = {intent: dept for dept, intents in CFG['departments'].items() for intent in intents}
DEPTS = list(CFG['departments'])
GENERAL = 'general_support'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(rel):
    return [json.loads(line) for line in (ROOT / rel).read_text(encoding='utf-8').splitlines()]


def route(row):
    probs = row.get('probabilities')
    if not probs:
        return DEPT[row['predicted']], None
    scores = Counter()
    for intent, p in probs.items():
        scores[DEPT[intent]] += p
    dept, score = scores.most_common(1)[0]
    return dept, score


def macro_f1(truth, pred, labels):
    f1s = []
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(truth, pred))
        fp = sum(t != label and p == label for t, p in zip(truth, pred))
        fn = sum(t == label and p != label for t, p in zip(truth, pred))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s)


def single_intent(rows, true_key):
    truth_i = [r[true_key] if isinstance(r[true_key], str) else r[true_key][0] for r in rows]
    pred_i = [r['predicted'] for r in rows]
    routed = [route(r)[0] for r in rows]
    truth_d = [DEPT[t] for t in truth_i]
    intent_errors = [i for i, (t, p) in enumerate(zip(truth_i, pred_i)) if t != p]
    cross = [i for i in intent_errors if truth_d[i] != routed[i]]
    rescued = [i for i, (t, p) in enumerate(zip(truth_d, routed)) if t != p and i not in intent_errors]
    return {
        'n': len(rows),
        'intent_correct': len(rows) - len(intent_errors),
        'department_correct': sum(t == p for t, p in zip(truth_d, routed)),
        'department_macro_f1': macro_f1(truth_d, routed, DEPTS),
        'intent_errors': len(intent_errors),
        'intent_errors_same_department': len(intent_errors) - len(cross),
        'intent_errors_cross_department': len(cross),
        'routing_errors_with_correct_intent': len(rescued),
        'cross_department_errors': [{'id': rows[i]['id'], 'text': rows[i]['text'], 'true': truth_i[i],
                                     'predicted': pred_i[i], 'true_department': truth_d[i],
                                     'routed': routed[i]} for i in cross + rescued],
    }


def main():
    sets = CFG['sets']
    out = {'config': CFG, 'config_sha256': sha256(ROOT / 'configs/routing_v1.json'),
           'script_sha256': sha256(Path(__file__)),
           'inputs_sha256': {k: sha256(ROOT / v) for k, v in sets.items()}, 'test_used_for_decisions': False}
    out['validation'] = single_intent(read(sets['validation']), 'true')
    out['test'] = single_intent(read(sets['test']), 'true')

    challenge = read(sets['challenge_v1'])
    single = [r for r in challenge if r['expected_action'] == 'classify']
    out['challenge_v1'] = single_intent(single, 'expected_intents')
    neg = [r for r in single if r['slice'] == 'negation']
    out['challenge_v1']['negation'] = {k: single_intent(neg, 'expected_intents')[k]
                                       for k in ['n', 'intent_correct', 'department_correct']}

    unsupported = {}
    for slice_name in ['ambiguous', 'out_of_scope', 'multiple']:
        rows = [r for r in challenge if r['slice'] == slice_name]
        routed = [route(r) for r in rows]
        ok = []
        for r, (dept, _) in zip(rows, routed):
            allowed = {GENERAL} | ({DEPT[i] for i in r['expected_intents']} if slice_name == 'multiple' else set())
            ok.append(dept in allowed)
        unsupported[slice_name] = {'n': len(rows), 'acceptable_without_threshold': sum(ok),
                                   'routed_to': dict(Counter(d for d, _ in routed))}
    out['challenge_v1']['unsupported'] = unsupported

    thresholds = {}
    for tau in CFG['thresholds_reported']:
        auto_ok = auto_wrong = triage_single = triage_unsupported = auto_unsupported_ok = auto_unsupported_bad = 0
        for r in challenge:
            dept, score = route(r)
            auto = score >= tau
            if r['expected_action'] == 'classify':
                if not auto:
                    triage_single += 1
                elif dept == DEPT[r['expected_intents'][0]]:
                    auto_ok += 1
                else:
                    auto_wrong += 1
            else:
                allowed = {GENERAL} | ({DEPT[i] for i in r['expected_intents']} if r['slice'] == 'multiple' else set())
                if not auto:
                    triage_unsupported += 1
                elif dept in allowed:
                    auto_unsupported_ok += 1
                else:
                    auto_unsupported_bad += 1
        thresholds[str(tau)] = {
            'single_auto_correct': auto_ok, 'single_auto_wrong': auto_wrong, 'single_to_triage': triage_single,
            'unsupported_to_triage': triage_unsupported, 'unsupported_auto_acceptable': auto_unsupported_ok,
            'unsupported_auto_misrouted': auto_unsupported_bad}
    out['challenge_v1']['thresholds'] = thresholds

    dest = ROOT / 'reports/experiments/routing_v1'
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'results.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
    for name in ['validation', 'test', 'challenge_v1']:
        s = out[name]
        print(f"{name:<13} n={s['n']:<5} intent {s['intent_correct']}/{s['n']}  department {s['department_correct']}/{s['n']}  "
              f"intent errors {s['intent_errors']} (same dept {s['intent_errors_same_department']}, cross {s['intent_errors_cross_department']})  "
              f"dept macro-F1 {s['department_macro_f1']:.4f}")
    print(json.dumps({k: out['challenge_v1'][k] for k in ['negation', 'unsupported', 'thresholds']}, indent=1))
    for name in ['validation', 'test', 'challenge_v1']:
        for e in out[name]['cross_department_errors']:
            print(name, e)


if __name__ == '__main__':
    main()
