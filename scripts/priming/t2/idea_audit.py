"""Blind, stratified annotation audit of the revised TV Tropes weighted runs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import NormalDist
import csv
import math

import numpy as np

from writing_assistant.priming.tags import fair_l3ae as f
from writing_assistant.priming.tags.fair_data import prepare
from writing_assistant.priming.tags.fair_review import cohorts
from writing_assistant.priming.tags.jepa_bands import _mask_metadata
from writing_assistant.priming.tags.matrix import write_json, read_json
from writing_assistant.priming.tags.review_protocol import vocabulary


def panel(study, matrix_root, dest):
    dest.mkdir(parents=True, exist_ok=True)
    matrix, out, fit, _ = prepare('tvtropes', study, matrix_root, 20000)
    rows = _mask_metadata(matrix)
    vocab = vocabulary(matrix)
    full = Counter(tag for row in rows for tag in row['masked'] if tag in vocab)
    bands = cohorts(vocab)
    keys = ('ease8192', 'ease16384', 'description')
    tables = {}
    target_weight = {tag: vocab[tag]['train_support'] ** -.5 for tag in full}
    full_weight = sum(full[t] * target_weight[t] for t in full)
    settings = {}
    for key, cap in zip(keys, (8192, 16384, 16384), strict=True):
        ids, support = fit[0][:cap], fit[2][:cap]
        obs = f.observations(rows, ids)
        gram = f.gram_at(out, out / f'ease-{cap}', fit, cap)
        if key == 'description':
            d = read_json(out / 'l3ae-description-16384-fine-loop-dev.json')
            config = d['selected']['l3ae']['weighted']
            total, reg, frac, a = map(float, config.split('/'))
            p = f.precision_for(out, gram, int(total), cap)
            names = np.load(out / 'l3ae-description-16384-vectors/vectors.npy')[1:].astype(np.float64)
            names /= np.linalg.norm(names, axis=1, keepdims=True)
            w = f.combined(p, f.l3ae_delta(p, p @ names, f.semantic_factors(names, reg)), total * frac)
        else:
            d = read_json(out / f'ease-{cap}-fine-loop-dev.json')
            config = d['selected']['weighted']
            _, total, a = config.split('/')
            a = float(a)
            w = f.combined(f.precision_for(out, gram, int(total), cap), None, 0.)
        ranked = f.rank(w, ids, obs, support, (a,), k=10)[a]
        del w
        hit = Counter()
        for trial, r in zip(rows, ranked, strict=True):
            hit.update(set(r).intersection(trial['masked']))
        report = d['metrics'][config]['weighted']['recall']
        if not math.isclose(sum(hit[t] * target_weight[t] for t in full) / full_weight, report):
            raise ValueError(f'{key} did not replay its saved weighted recall')
        settings[key] = config
        tables[key] = hit
        print(key, config, report, flush=True)

    data = {t: [full[t] * weight, *(tables[k][t] * weight for k in keys)] for t, weight in target_weight.items()}
    # Certainty terms have the largest leverage on either a comparison or any
    # numerator. The remaining terms are sampled within band, by hit pattern.
    delta = sorted(full, key=lambda t: (-(max(data[t][1:]) - min(data[t][1:])), t))
    score = sorted(full, key=lambda t: (-max(data[t][1:]), t))
    sure = set(delta[:60]) | set(score[:40])
    groups = defaultdict(list)
    for t in sorted(full):
        results = data[t][1:]
        kind = ('disagree' if min(results) < max(results) else
                'agree-hit' if max(results) else 'all-miss')
        groups['census' if t in sure else f'{bands[t]}/{kind}'].append(t)
    rng = np.random.default_rng(24071)
    sample = {}
    for group, pop in groups.items():
        if group == 'census':
            selected = pop
        else:
            kind = group.split('/')[-1]
            n = min(len(pop), {'disagree': 38, 'agree-hit': 20, 'all-miss': 24}[kind])
            selected = list(rng.choice(pop, n, replace=False))
        sample[group] = {'size': len(pop), 'tags': selected}
    lookup = {}
    order = sorted(t for g in sample.values() for t in g['tags'])
    rng.shuffle(order)
    with (dest / 'blank.tsv').open('w', newline='') as outfile:
        writer = csv.writer(outfile, delimiter='\t')
        writer.writerow(['id', 'term', 'label'])
        for i, t in enumerate(order, 1):
            lookup[i] = t
            writer.writerow([i, vocab[t]['term'], ''])
    write_json(dest / 'design.json', {'arms': keys, 'settings': settings, 'sample': sample,
                                      'values': data, 'ids': lookup})
    print(len(order))


def score(study, dest):
    d = read_json(dest / 'design.json')
    labels = {}
    with (dest / 'labels.tsv').open() as infile:
        for row in csv.DictReader(infile, delimiter='\t'):
            tag = d['ids'][row['id']]
            if tag in labels or row['label'] not in ('idea', 'not-idea', 'unclear'):
                raise ValueError(f"bad idea label: {row['id']}")
            labels[tag] = row['label']
    if labels.keys() != set(d['ids'].values()):
        raise ValueError('incomplete idea labels')
    z = NormalDist().inv_cdf(.975)

    def survey(ambiguous):
        cells = []
        for g in d['sample'].values():
            values = np.array([d['values'][t] for t in g['tags']])
            keep = np.array([labels[t] == 'idea' or (ambiguous and labels[t] == 'unclear') for t in g['tags']])
            cells.append((g['size'], values * keep[:, None]))
        totals = sum(N * sample.mean(axis=0) for N, sample in cells)

        def ratio(contrast, bounded=False):
            rate = float(totals[1:] @ contrast / totals[0])
            # Linearize the ratio around its estimate, within finite-population strata.
            var = sum(
                N**2 * (1 - len(s) / N) / len(s) * (s[:, 1:] @ contrast - rate * s[:, 0]).var(ddof=1)
                for N, s in cells if N > len(s)
            )
            error = (z * var**.5) / totals[0]
            ci = [rate - error, rate + error]
            return {'recall_or_difference':rate, 'design_95': [max(0, ci[0]), min(1, ci[1])] if bounded else ci}

        arms = d['arms']
        basis = np.eye(len(arms))
        return {'estimated_weighted_idea_targets':totals[0],
                'estimated_weighted_idea_hits': dict(zip(arms, totals[1:], strict=True)),
                'arms': {key: ratio(b, True) for key, b in zip(arms, basis, strict=True)},
                'paired': {f'{arms[j]} minus {arms[i]}': ratio(basis[j] - basis[i])
                           for i, j in combinations(range(len(arms)), 2)}}

    def wilson(h, n):
        p = h / n
        ctr = (p + z*z / (2*n)) / (1 + z*z / n)
        r = z * ((p * (1-p) + z*z / (4*n)) / n)**.5 / (1 + z*z / n)
        return [ctr - r, ctr + r]

    ao = read_json(study / 'ao3-hand-target-recovery.json')
    result = {
        'labelling': Counter(labels.values()), 'unique_target_population': len(d['values']),
        'strata': {g: {'N': s['size'], 'n': len(s['tags'])} for g, s in d['sample'].items()},
        'primary': survey(False), 'sensitivity_all_unclear_as_idea': survey(True),
        'ao3_sample': {m: {'hits': a['counts']['torso']['hits'],
                         'targets': a['counts']['torso']['targets'],
                         'wilson_95': wilson(a['counts']['torso']['hits'], a['counts']['torso']['targets'])}
                      for m, a in ao['methods'].items()}
    }
    write_json(dest / 'result.json', result)


def main():
    parser = ArgumentParser()
    parser.add_argument('step', choices=('panel', 'score'))
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--matrix-root', type=Path)
    args = parser.parse_args()
    if args.step == 'panel':
        if args.matrix_root is None:
            parser.error('--matrix-root is required to build the panel')
        panel(args.study, args.matrix_root, args.out)
    else:
        score(args.study, args.out)


if __name__ == '__main__':
    main()
