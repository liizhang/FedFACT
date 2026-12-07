"""Compute disparities only on observed groups."""

from math import isfinite


def finite_mean(values):
    valid = [value for value in values if isfinite(value)]
    return sum(valid) / len(valid) if valid else float('nan')


def finite_max(values):
    return max((value for value in values if isfinite(value)), default=float('nan'))


def merge_confusions(confusions):
    """Pool sample counts, including clients without a local comparison."""
    merged = {}
    for confusion in confusions:
        for group, rows in confusion.items():
            for label, predictions in rows.items():
                counts = merged.setdefault(group, {}).setdefault(label, {})
                for prediction, count in predictions.items():
                    counts[prediction] = counts.get(prediction, 0) + int(count)
    return merged


def confusion_fairness(confusion, fairness_type, groups, labels):
    """Return absolute metrics and signed disparities from C[A][Y][prediction].

    Undefined disparities are NaN. The binary EO components are ordered by
    true label (1, 0) to match the two rows of the EO dual parameters.
    """
    if fairness_type in ('binary', 'groupwise'):
        return _binary_fairness(confusion)
    if fairness_type in ('multiclass', 'subgroup'):
        return _multiclass_fairness(confusion, tuple(groups), tuple(labels))
    raise ValueError(f'Unsupported fairness type: {fairness_type}')


def _gap(positive_1, count_1, positive_0, count_0):
    if count_1 == 0 or count_0 == 0:
        return float('nan')
    return positive_1 / count_1 - positive_0 / count_0


def _binary_fairness(confusion):
    rows = {(a, y): confusion.get(a, {}).get(y, {})
            for a in (0, 1) for y in (0, 1)}
    totals = {key: sum(row.values()) for key, row in rows.items()}
    positives = {key: row.get(1, 0) for key, row in rows.items()}
    dp = _gap(positives[1, 0] + positives[1, 1], totals[1, 0] + totals[1, 1],
              positives[0, 0] + positives[0, 1], totals[0, 0] + totals[0, 1])
    eo = [_gap(positives[1, y], totals[1, y], positives[0, y], totals[0, y])
          for y in (1, 0)]
    return {'DP': abs(dp), 'EO': finite_max(map(abs, eo))}, {'DP': dp, 'EO': eo}


def _multiclass_fairness(confusion, groups, labels):
    # Keep FedFACT's group-to-population definition for multiclass DP and EOP.
    rows = {(a, y): confusion.get(a, {}).get(y, {}) for a in groups for y in labels}
    row_totals = {key: sum(row.values()) for key, row in rows.items()}
    group_totals = {a: sum(row_totals[a, y] for y in labels) for a in groups}
    label_totals = {y: sum(row_totals[a, y] for a in groups) for y in labels}
    population = sum(group_totals.values())
    group_predictions = {(a, p): sum(rows[a, y].get(p, 0) for y in labels)
                         for a in groups for p in labels}
    total_predictions = {y: sum(group_predictions[a, y] for a in groups) for y in labels}
    correct = {y: sum(rows[a, y].get(y, 0) for a in groups) for y in labels}
    dp_is_comparable = sum(n > 0 for n in group_totals.values()) >= 2
    eop_is_comparable = {y: sum(row_totals[a, y] > 0 for a in groups) >= 2 for y in labels}

    dp = {a: {y: (_gap(group_predictions[a, y], group_totals[a],
                       total_predictions[y], population) if dp_is_comparable else float('nan'))
              for y in labels} for a in groups}
    eop = {a: {y: (_gap(rows[a, y].get(y, 0), row_totals[a, y], correct[y], label_totals[y])
                   if eop_is_comparable[y] else float('nan'))
               for y in labels} for a in groups}
    measures = {
        'multi_DP': finite_max(abs(value) for row in dp.values() for value in row.values()),
        'multi_EOP': finite_max(abs(value) for row in eop.values() for value in row.values()),
    }
    return measures, {'DP': dp, 'EOP': eop}
