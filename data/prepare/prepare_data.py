"""Build the SQL/configuration manifest used before PostgreSQL data collection."""

from collections import Counter, defaultdict
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import gzip
import json
import math
import os
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory


SEED = 42
SPLITS = ("train", "val", "test")
SPLIT_WEIGHTS = (8, 1, 1)
# CEB shares IMDb with JOB. The benchmark scale is part of the original split seed.
DATABASES = {"job": "job", "ceb": "job", "tpch": "tpch_sf1", "tpcds": "tpcds_sf1"}
TEMPLATE_WORKLOADS = {"tpch", "tpcds"}
BLOCK_KB = 8
BLOCK_KNOBS = {"effective_cache_size", "min_parallel_index_scan_size", "min_parallel_table_scan_size"}
GEQO_FIELDS = (
    "geqo_threshold", "geqo_effort", "geqo_pool_size", "geqo_generations",
    "geqo_selection_bias", "geqo_seed",
)
JIT_COSTS = ("jit_above_cost", "jit_inline_above_cost", "jit_optimize_above_cost")
JIT_FIELDS = (*JIT_COSTS, "jit_tuple_deforming")


def choices(spec):
    if spec["type"] == "enum":
        return spec["values"]
    return [spec["min"]] if spec["min"] == spec["max"] else ["off", "on"]


def pg_number(value):
    """Match the precision at which PostgreSQL reports real-valued settings."""
    return float(format(float(value), ".6g"))


def bounded_number(spec, value):
    low, high = spec["min"], spec["max"]
    value = min(max(value, low), high)
    if spec["type"] == "int":
        return int(value)
    value = pg_number(value)
    if not low <= value <= high:
        above = value > high
        boundary = Decimal(str(high if above else low))
        unit = Decimal(1).scaleb(boundary.adjusted() - 5)
        value = float(boundary.quantize(unit, rounding=ROUND_FLOOR if above else ROUND_CEILING))
    if not low <= value <= high:
        raise ValueError("No PostgreSQL readback value fits the sampling bounds.")
    return value


def sample_value(name, spec, coordinate):
    kind = spec["type"]
    if kind in ("bool", "enum"):
        values = choices(spec)
        return values[int(coordinate * len(values))]

    low, high = spec["min"], spec["max"]
    if name in JIT_COSTS and low != high:
        # Give the disabled threshold, zero and the positive range equal opportunity.
        values = [value for value in (-1.0, 0.0) if low <= value <= high]
        if high > 0:
            values.append(None)
        index = int(coordinate * len(values))
        if values[index] is not None:
            return values[index]
        fraction = coordinate * len(values) - index
        positive = max(0, low) + fraction * (high - max(0, low))
        return bounded_number(spec, high if positive == 0 else positive)
    if name in ("work_mem", "effective_cache_size"):
        value = math.exp(math.log(low) + coordinate * (math.log(high) - math.log(low)))
        return bounded_number(spec, round(value))
    if name in ("geqo_pool_size", "geqo_generations") and low == 0 and high > 0:
        if coordinate < 0.5:
            return 0
        coordinate = (coordinate - 0.5) * 2
        low = 2 if name == "geqo_pool_size" else 1
        if low > high:
            return 0
    if kind == "int":
        return min(high, low + int(coordinate * (high - low + 1)))
    return bounded_number(spec, low + coordinate * (high - low))


def normalize_config(config, defaults, bounds):
    """Collapse inactive GEQO/JIT settings and align capacities to PostgreSQL blocks."""
    if config["geqo"] == "off":
        config.update({name: defaults[name] for name in GEQO_FIELDS})
    elif config["geqo_pool_size"] >= 2:
        config["geqo_effort"] = defaults["geqo_effort"]

    if config["jit"] == "off":
        config.update({name: defaults[name] for name in JIT_FIELDS})
    elif config["jit_above_cost"] < 0:
        config.update({name: defaults[name] for name in JIT_FIELDS[1:]})

    for name in BLOCK_KNOBS:
        low = math.ceil(bounds[name]["min"] / BLOCK_KB) * BLOCK_KB
        high = (bounds[name]["max"] // BLOCK_KB) * BLOCK_KB
        if low > high:
            raise ValueError(f"{name}: range contains no whole PostgreSQL block.")
        config[name] = max(low, min(high, (config[name] // BLOCK_KB) * BLOCK_KB))


def sample_configs(bounds, count):
    """Use the original LHS mapping and keep one unique knob assignment per SQL."""
    from scipy.stats import qmc

    defaults = {}
    dimensions = []
    for name, spec in sorted(bounds.items()):
        kind = spec["type"]
        if kind in ("bool", "enum"):
            defaults[name] = spec["default"]
            varied = len(choices(spec)) > 1
        else:
            defaults[name] = int(spec["default"]) if kind == "int" else pg_number(spec["default"])
            varied = spec["min"] != spec["max"]
        if varied and not (name in JIT_FIELDS and choices(bounds["jit"]) == ["off"]):
            dimensions.append(name)

    # The collection budget for a base hash operation is twice the work_mem ceiling.
    hash_budget_kb = 2 * bounds["work_mem"]["max"]
    sampler = qmc.LatinHypercube(d=len(dimensions), scramble=True, seed=SEED)
    configs, seen = [], set()
    attempts = 0
    limit = max(64, count * 32)
    while len(configs) < count and attempts < limit:
        points = sampler.random(min(count - len(configs), limit - attempts))
        attempts += len(points)
        for point in points:
            config = defaults.copy()
            coordinates = dict(zip(dimensions, map(float, point)))
            for name, coordinate in coordinates.items():
                config[name] = sample_value(name, bounds[name], coordinate)
            if "hash_mem_multiplier" in coordinates:
                spec = bounds["hash_mem_multiplier"].copy()
                spec["max"] = min(spec["max"], hash_budget_kb / config["work_mem"])
                if spec["max"] < spec["min"]:
                    continue
                config["hash_mem_multiplier"] = sample_value(
                    "hash_mem_multiplier", spec, coordinates["hash_mem_multiplier"]
                )
            if config["work_mem"] * config["hash_mem_multiplier"] > hash_budget_kb:
                continue
            normalize_config(config, defaults, bounds)
            key = tuple(config[name] for name in sorted(config))
            if key not in seen:
                seen.add(key)
                configs.append(config)
    if len(configs) != count:
        raise ValueError(f"Could only generate {len(configs)} of {count} distinct configurations.")
    return configs


def assign_splits(records):
    groups = defaultdict(list)
    for row in records:
        groups[(row["workload"], row["template"])].append(row)
    for (workload, template), group in groups.items():
        group.sort(key=lambda row: row["qid"])
        rng = random.Random(f"{SEED}:{DATABASES[workload]}:{template}")
        rng.shuffle(group)

        size = len(group)
        if size < 3:
            split_sizes = (1, 0, size - 1)
        else:
            quotas = [size * weight for weight in SPLIT_WEIGHTS]
            split_sizes = [quota // 10 for quota in quotas]
            order = list(range(len(SPLITS)))
            rng.shuffle(order)
            order.sort(key=lambda index: -(quotas[index] % 10))
            for index in order[:size - sum(split_sizes)]:
                split_sizes[index] += 1
            for index, count in enumerate(split_sizes):
                if count == 0:
                    largest = split_sizes.index(max(split_sizes))
                    split_sizes[largest] -= 1
                    split_sizes[index] += 1

        start = 0
        for split, count in zip(SPLITS, split_sizes):
            for row in group[start:start + count]:
                row["split"] = split
            start += count


def natural_order(row):
    stem = row["qid"].split("_", 1)[1]
    name = f"{DATABASES[row['workload']]}/{stem}.sql"
    return [int(part) if part.isdecimal() else part for part in re.split(r"([0-9]+)", name)]


def template_name(stem):
    template, separator, instance = stem.rpartition("_")
    if separator and template and instance.isdecimal():
        return template
    return stem


def collected_records(dataset_root, workloads=DATABASES):
    for workload in workloads:
        prefix = DATABASES[workload] if workload == "ceb" else workload
        for split in SPLITS:
            path = dataset_root / workload / f"{split}.jsonl.gz"
            with gzip.open(path, "rt", encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    qid = row["query_id"]
                    stem = qid.removeprefix(prefix + "_")
                    record = {
                        "workload": workload,
                        "template": template_name(stem),
                        "qid": qid,
                        "split": split,
                        "config_id": row["config_id"],
                        "config": row["config"] if row["status"] == "ok" else row["requested_config"],
                        "status": row["status"],
                        "actual_ms": row["runtime_ms"],
                        "sql": row["sql"],
                    }
                    if workload in TEMPLATE_WORKLOADS:
                        record["dataset_file"] = path.relative_to(dataset_root.parent.parent).as_posix()
                    else:
                        record["sql_file"] = f"data/sql/{workload}/{stem}.sql"
                    yield record


def workload_queries(sql_root, workload, dataset_root):
    if dataset_root is not None and workload in TEMPLATE_WORKLOADS:
        # Use the collected instances when the bundled directory holds templates.
        for row in collected_records(dataset_root, (workload,)):
            yield {key: row[key] for key in ("workload", "template", "qid", "sql", "dataset_file")}
        return

    prefix = DATABASES[workload] if workload == "ceb" else workload
    for path in (sql_root / workload).rglob("*.sql"):
        yield {
            "workload": workload, "template": template_name(path.stem),
            "qid": f"{prefix}_{path.stem}", "sql_file": path.relative_to(sql_root).as_posix(),
        }


def generate_records(sql_root, bounds, *, dataset_root=None):
    records, query_ids = [], set()
    for workload in DATABASES:
        for row in workload_queries(sql_root, workload, dataset_root):
            qid = row["qid"]
            if qid in query_ids:
                raise ValueError(f"Duplicate query ID: {qid}")
            query_ids.add(qid)
            records.append(row)
    if not records:
        raise ValueError(f"No SQL files found under the workload folders in {sql_root}.")

    records.sort(key=natural_order)
    configs = list(enumerate(sample_configs(bounds, len(records))))
    random.Random(SEED).shuffle(configs)
    for row, (config_id, config) in zip(records, configs, strict=True):
        row.update(config_id=config_id, config=config, status="pending", actual_ms=None)
    assign_splits(records)
    return records


def prepare(args, root):
    output = args.output
    if output.exists():
        raise FileExistsError(f"Choose a new dataset file. Already exists: {output}")
    data_root = root / "data"
    if args.sql_dir is None:
        records = collected_records(data_root / "dataset")
        sql_root = root
    else:
        sql_root = args.sql_dir
        bounds = json.loads((data_root / "prepare" / "knobs.json").read_text(encoding="utf-8"))
        packaged = sql_root.resolve() == (data_root / "sql").resolve()
        dataset_root = data_root / "dataset" if packaged else None
        records = generate_records(sql_root, bounds, dataset_root=dataset_root)

    counts = Counter()
    # Publish a complete file without replacing an existing dataset.
    with TemporaryDirectory(dir=output.parent) as temporary:
        path = Path(temporary) / "dataset.jsonl"
        with path.open("w", encoding="utf-8") as target:
            for row in records:
                sql = row.get("sql")
                if sql is None:
                    sql = (sql_root / row["sql_file"]).read_text(encoding="utf-8")
                if not sql.strip():
                    raise ValueError(f"Empty SQL for query {row['qid']}.")
                target.write(json.dumps(dict(row, sql=sql), ensure_ascii=False, allow_nan=False) + "\n")
                counts[row["split"]] += 1
        os.link(path, output)

    sizes = ", ".join(f"{split}={counts[split]:,}" for split in SPLITS)
    print(f"Saved {sum(counts.values()):,} SQL/configuration pairs to {output} ({sizes}).")
