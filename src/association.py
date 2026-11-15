"""Dependency-free, one-to-one association for the lightweight trackers."""

import math


def maximum_weight_assignment(row_count, column_count, candidates):
    """Return globally best positive-score pairs, allowing either side unmatched.

    ``candidates`` contains (row, column, score) triples for permitted matches.
    Dummy columns let every track decline a match; absent pairs are forbidden.
    The rectangular Hungarian algorithm avoids the ID fragmentation caused by
    choosing the single strongest edge greedily in a crowded frame.
    """
    if row_count < 0 or column_count < 0:
        raise ValueError("Assignment dimensions must be non-negative.")
    scores = [dict() for _ in range(row_count)]
    for row, column, score in candidates:
        if not 0 <= row < row_count or not 0 <= column < column_count:
            raise ValueError("Assignment candidate index is out of bounds.")
        if not math.isfinite(score):
            raise ValueError("Assignment scores must be finite.")
        if score > 0:
            scores[row][column] = max(scores[row].get(column, 0.0), score)
    if not row_count or not column_count:
        return []

    # Potentials and column-to-row matching use a sentinel at index zero.
    columns = column_count + row_count
    u, v = [0.0] * (row_count + 1), [0.0] * (columns + 1)
    matched_row, previous = [0] * (columns + 1), [0] * (columns + 1)
    for row in range(1, row_count + 1):
        matched_row[0] = row
        column = 0
        distances = [math.inf] * (columns + 1)
        used = [False] * (columns + 1)
        while True:
            used[column] = True
            current_row = matched_row[column]
            delta, next_column = math.inf, 0
            for other in range(1, columns + 1):
                if used[other]:
                    continue
                if other <= column_count:
                    value = scores[current_row - 1].get(other - 1)
                    cost = -value if value is not None else math.inf
                else:
                    cost = 0.0
                reduced = cost - u[current_row] - v[other]
                if reduced < distances[other]:
                    distances[other], previous[other] = reduced, column
                if distances[other] < delta:
                    delta, next_column = distances[other], other
            for other in range(columns + 1):
                if used[other]:
                    u[matched_row[other]] += delta
                    v[other] -= delta
                else:
                    distances[other] -= delta
            column = next_column
            if not matched_row[column]:
                break
        while column:
            before = previous[column]
            matched_row[column] = matched_row[before]
            column = before
    return [(matched_row[column] - 1, column - 1)
            for column in range(1, column_count + 1)
            if matched_row[column]]
