#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    double size, probability, calls, rows, planner_rows, bytes, planner_bytes;
} GroupTotals;

enum { OTHER_NODE, NESTED_LOOP, AGGREGATE, STOP_NODE };
enum { OTHER_EDGE, OUTER, INNER, SUBPLAN_EDGE };

int accumulate_operator_state(
    size_t node_count, size_t groups,
    const int64_t *parent, const int64_t *query,
    const uint8_t *kind, const uint8_t *edge, const uint8_t *filter,
    const uint8_t *membership, const double *plan_rows, const double *width,
    const double *rows, const double *initial, const double *probability,
    int64_t *outer, uint8_t *blocked, double *adjusted, GroupTotals *totals
) {
    for (size_t node = 0; node < node_count; ++node) {
        outer[node] = -1;
    }

    for (size_t child = 0; child < node_count; ++child) {
        int64_t owner = parent[child];
        if (owner >= 0 && kind[owner] == NESTED_LOOP && edge[child] == OUTER) {
            if (outer[owner] >= 0) {
                return 1;
            }
            outer[owner] = (int64_t)child;
        }
    }

    for (size_t child = 0; child < node_count; ++child) {
        int64_t owner = parent[child];
        double calls = initial[child];
        blocked[child] = 0;
        if (owner < 0) {
            calls = 1.0;
        } else {
            blocked[child] = blocked[owner] || kind[owner] == STOP_NODE
                          || filter[owner] || edge[child] == SUBPLAN_EDGE;
            if (!blocked[child]) {
                if (kind[owner] == NESTED_LOOP && edge[child] == INNER) {
                    if (outer[owner] < 0) {
                        return 2;
                    }
                    calls = adjusted[owner] * rows[outer[owner]];
                } else if (
                    (kind[owner] == NESTED_LOOP || kind[owner] == AGGREGATE)
                    && edge[child] == OUTER
                ) {
                    calls = adjusted[owner];
                }
            }
        }
        adjusted[child] = calls;

        double output_rows = rows[child] * calls;
        double output_bytes = output_rows * width[child];
        double planner_bytes = plan_rows[child] * width[child];
        if (!isfinite(output_rows) || !isfinite(output_bytes)) {
            return 3;
        }
        GroupTotals *query_totals = totals + (size_t)query[child] * groups;
        const uint8_t *node_groups = membership + child * groups;
        for (size_t group = 0; group < groups; ++group) {
            if (node_groups[group]) {
                GroupTotals *value = query_totals + group;
                value->size += 1.0;
                value->probability += probability[child];
                value->calls += calls;
                value->rows += output_rows;
                value->planner_rows += plan_rows[child];
                value->bytes += output_bytes;
                value->planner_bytes += planner_bytes;
            }
        }
    }
    return 0;
}
