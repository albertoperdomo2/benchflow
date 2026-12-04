import json
import logging
import subprocess
import os
from pathlib import Path
from typing import Any


from ..benchmarks.readers.guidellm import (
    extract_metrics_from_benchmark,
)
from ..ui import configure_logging, emit

# Configure logging level from environment variable
log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
configure_logging(log_level)
logger = logging.getLogger(__name__)

class BenchmarkExecutionError(RuntimeError):
    """The native process, preflight or replay auditor failed."""


def _stringify_data_profile_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":"))
    return value


def _rates_to_string(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        cleaned = [str(item).strip() for item in value if str(item).strip()]
        return ",".join(cleaned) if cleaned else None
    cleaned = str(value).strip()
    return cleaned or None


def _decode_guidellm_scalar(value: Any) -> Any:
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return raw
        lowered = raw.lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        if lowered == "null":
            return None
        try:
            return int(raw)
        except ValueError:
            pass
        try:
            return float(raw)
        except ValueError:
            pass
        if raw[0] in "[{":
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw
    return value


def _decode_guidellm_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _decode_guidellm_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_guidellm_value(item) for item in value]
    return _decode_guidellm_scalar(value)


def _parse_guidellm_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return _decode_guidellm_value(value)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return {}
        try:
            parsed_json = json.loads(raw)
        except json.JSONDecodeError:
            parsed_json = None
        if isinstance(parsed_json, dict):
            return _decode_guidellm_value(parsed_json)
        if "=" in raw:
            return {
                key: _decode_guidellm_scalar(item)
                for key, item in _parse_data_profile_config(raw).items()
            }
        return {"kind": raw}
    raise BenchmarkExecutionError(
        f"guidellm {field_name} must be a mapping, JSON object, or key=value string"
    )


def _parse_data_profile_config(data: str | None) -> dict[str, Any]:
    if not data:
        return {}

    raw = str(data).strip()
    if not raw:
        return {}

    try:
        parsed_json = json.loads(raw)
    except json.JSONDecodeError:
        parsed_json = None

    if isinstance(parsed_json, dict):
        parsed: dict[str, Any] = {}
        for key, value in parsed_json.items():
            clean_key = str(key).strip()
            if not clean_key:
                continue
            parsed[clean_key] = _stringify_data_profile_value(value)
        return parsed

    parsed: dict[str, Any] = {}
    for part in raw.split(","):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        clean_key = key.strip()
        if not clean_key:
            continue
        parsed[clean_key] = value.strip()
    return parsed


_GUIDELLM_PLURAL_FLAGS = {
    "constraints": "constraint",
    "data_preprocessors": "data_preprocessor",
    "labels": "label",
    "outputs": "output",
    "overrides": "override",
}


def _guidellm_flag_name(key: str) -> str:
    return f"--{_GUIDELLM_PLURAL_FLAGS.get(key, key).replace('_', '-')}"


def _merge_guidellm_mapping(
    args: dict[str, Any],
    key: str,
    updates: dict[str, Any],
) -> None:
    current = _parse_guidellm_mapping(args.pop(key, None), key)
    current.update(_decode_guidellm_value(updates))
    args[key] = current


def _ensure_guidellm_mapping(
    args: dict[str, Any],
    key: str,
    defaults: dict[str, Any],
    updates: dict[str, Any] | None = None,
) -> None:
    current = _parse_guidellm_mapping(args.pop(key, None), key)
    for default_key, default_value in _decode_guidellm_value(defaults).items():
        current.setdefault(default_key, default_value)
    if updates:
        current.update(_decode_guidellm_value(updates))
    args[key] = current


def _normalize_guidellm_benchmark_args(
    *,
    target: str,
    model: str,
    benchmark_args: dict[str, Any],
    output_path: str,
) -> dict[str, Any]:
    args = _decode_guidellm_value(benchmark_args)

    backend_defaults = {
        "kind": "openai_http",
        "timeout": 600,
        "validate_backend": False,
    }
    if target.startswith("https://"):
        backend_defaults["verify"] = False
    _ensure_guidellm_mapping(
        args,
        "backend",
        backend_defaults,
        {"target": target, "model": model},
    )

    if "profile" not in args:
        args["profile"] = {"kind": "synchronous"}
    if "data" not in args:
        args["data"] = {
            "kind": "synthetic_text",
            "prompt_tokens": 1000,
            "output_tokens": 1000,
        }
    _ensure_guidellm_mapping(
        args,
        "tokenizer",
        {"kind": "huggingface_auto", "model": model},
    )

    outputs = [{"kind": "json", "path": str(output_path)}]
    for output_key in ("output", "outputs"):
        if output_key not in args:
            continue
        value = args.pop(output_key)
        outputs.extend(value if isinstance(value, list) else [value])
    args["output"] = _decode_guidellm_value(outputs)

    args.pop("pre_warmup", None)
    args.setdefault("disable_console_interactive", True)
    return args


def _guidellm_cli_value(value: Any) -> str:
    decoded = _decode_guidellm_value(value)
    if isinstance(decoded, (dict, list)):
        return json.dumps(decoded, separators=(",", ":"))
    return str(decoded)


def _guidellm_override_value(value: Any) -> str:
    decoded = _decode_guidellm_value(value)
    if isinstance(decoded, list):
        return ",".join(str(item) for item in decoded)
    return _guidellm_cli_value(decoded)


def _append_guidellm_cli_arg(cmd: list[str], key: str, value: Any) -> None:
    if value is None or value == "":
        return

    flag = _guidellm_flag_name(key)
    if isinstance(value, bool):
        if value:
            cmd.append(flag)
        return

    if key in {"label", "labels"} and isinstance(value, dict):
        for label_key, label_value in value.items():
            cmd.extend([flag, f"{label_key}={label_value}"])
        return

    if key in {"override", "overrides"}:
        values = value if isinstance(value, list) else [value]
        for item in values:
            if isinstance(item, dict):
                for override_key, override_value in item.items():
                    cmd.extend(
                        [
                            flag,
                            str(override_key),
                            _guidellm_override_value(override_value),
                        ]
                    )
            elif isinstance(item, list | tuple) and len(item) == 2:
                cmd.extend([flag, str(item[0]), _guidellm_override_value(item[1])])
            else:
                cmd.extend([flag, _guidellm_cli_value(item)])
        return

    if isinstance(value, list):
        for item in value:
            if item is None or item == "":
                continue
            cmd.extend([flag, _guidellm_cli_value(item)])
        return

    cmd.extend([flag, _guidellm_cli_value(value)])


def build_guidellm_v07_command(
    target: str,
    model: str,
    benchmark_args: dict[str, Any],
    output_path: str,
) -> list[str]:
    args = _normalize_guidellm_benchmark_args(
        target=target,
        model=model,
        benchmark_args=benchmark_args,
        output_path=output_path,
    )
    cmd = ["guidellm", "run"]
    for key, value in args.items():
        _append_guidellm_cli_arg(cmd, key, value)
    return cmd






def parse_multiturn_expression(expression: str, concurrency: int) -> str:
    """
    Parse expression containing '*concurrency' and replace with actual value.

    Examples:
        "2*concurrency" with concurrency=32 -> "64"
        "10*concurrency" with concurrency=64 -> "640"
        "128" with concurrency=32 -> "128"

    Args:
        expression: String expression that may contain '*concurrency'
        concurrency: The concurrency value to substitute

    Returns:
        Parsed string with concurrency substituted
    """
    expression = str(expression).strip()
    if "*concurrency" in expression.lower():
        # Extract the multiplier
        parts = expression.lower().split("*concurrency")
        try:
            multiplier = int(parts[0].strip())
            return str(multiplier * concurrency)
        except ValueError:
            logger.warning(f"Could not parse multiplier in expression: {expression}")
            return expression
    return expression


def parse_multiturn_data_param(data: str, concurrency: int) -> str:
    """
    Parse data parameter and replace *concurrency expressions.

    Example:
        "prompt_tokens=128,output_tokens=128,prefix_count=2*concurrency"
        with concurrency=32 becomes
        "prompt_tokens=128,output_tokens=128,prefix_count=64"

    Args:
        data: Data parameter string with potential *concurrency expressions
        concurrency: The concurrency value to substitute

    Returns:
        Parsed data string with concurrency values substituted
    """
    if not data:
        return data

    parts = []
    for part in data.split(","):
        if "=" in part:
            key, value = part.split("=", 1)
            parsed_value = parse_multiturn_expression(value.strip(), concurrency)
            parts.append(f"{key.strip()}={parsed_value}")
        else:
            parts.append(part.strip())

    return ",".join(parts)


def substitute_multiturn_expressions(value: Any, concurrency: int) -> Any:
    if isinstance(value, dict):
        return {
            key: substitute_multiturn_expressions(item, concurrency)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [substitute_multiturn_expressions(item, concurrency) for item in value]
    if not isinstance(value, str) or not _has_multiturn_expression(value):
        return value
    if "=" in value:
        return parse_multiturn_data_param(value, concurrency)
    return parse_multiturn_expression(value, concurrency)


def _guidellm_profile_mapping(benchmark_args: dict[str, Any]) -> dict[str, Any]:
    return _parse_guidellm_mapping(benchmark_args.get("profile"), "profile")


def _guidellm_override_items(benchmark_args: dict[str, Any]) -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    for key in ("override", "overrides"):
        value = benchmark_args.get(key)
        if value is None:
            continue
        values = value if isinstance(value, list) else [value]
        for item in values:
            if isinstance(item, dict):
                items.extend(
                    (str(item_key), item_value) for item_key, item_value in item.items()
                )
            elif isinstance(item, list | tuple) and len(item) == 2:
                items.append((str(item[0]), item[1]))
    return items


def guidellm_profile_mapping(benchmark_args: dict[str, Any]) -> dict[str, Any]:
    return _guidellm_profile_mapping(benchmark_args)


def guidellm_backend_mapping(benchmark_args: dict[str, Any]) -> dict[str, Any]:
    return _parse_guidellm_mapping(benchmark_args.get("backend"), "backend")


def guidellm_data_mapping(benchmark_args: dict[str, Any]) -> dict[str, Any]:
    return _parse_guidellm_mapping(benchmark_args.get("data"), "data")


def _guidellm_load_field(benchmark_args: dict[str, Any]) -> str | None:
    for key, _value in _guidellm_override_items(benchmark_args):
        if key.startswith("profile."):
            field = key.split(".", 1)[1]
            if field in {"streams", "rate", "max_concurrency", "sweep_size"}:
                return field
    profile = _guidellm_profile_mapping(benchmark_args)
    for field in ("streams", "rate", "max_concurrency", "sweep_size"):
        if field in profile:
            return field
    return None


def guidellm_load_field(benchmark_args: dict[str, Any]) -> str | None:
    return _guidellm_load_field(benchmark_args)


def _guidellm_load_values(benchmark_args: dict[str, Any]) -> list[Any]:
    field = _guidellm_load_field(benchmark_args)
    if field is None:
        return []
    override_key = f"profile.{field}"
    for key, value in _guidellm_override_items(benchmark_args):
        if key == override_key:
            if isinstance(value, list):
                return value
            if isinstance(value, str) and "," in value:
                return [part.strip() for part in value.split(",") if part.strip()]
            return [] if value is None else [value]
    value = _guidellm_profile_mapping(benchmark_args).get(field)
    if isinstance(value, list):
        return value
    return [] if value is None else [value]


def guidellm_load_values(benchmark_args: dict[str, Any]) -> list[Any]:
    return _guidellm_load_values(benchmark_args)


def guidellm_constraints(benchmark_args: dict[str, Any]) -> list[Any]:
    values: list[Any] = []
    for key in ("constraint", "constraints"):
        value = benchmark_args.get(key)
        if value is None:
            continue
        values.extend(value if isinstance(value, list) else [value])
    return _decode_guidellm_value(values)


def _guidellm_args_for_load(
    benchmark_args: dict[str, Any],
    load_value: Any,
) -> dict[str, Any]:
    iteration_args = substitute_multiturn_expressions(benchmark_args, int(load_value))
    field = _guidellm_load_field(iteration_args)
    if field is None:
        return iteration_args
    override_key = f"profile.{field}"
    override_items = _guidellm_override_items(iteration_args)
    if any(key == override_key for key, _value in override_items):
        iteration_args.pop("override", None)
        iteration_args.pop("overrides", None)
        iteration_args["override"] = [
            {
                key: load_value if key == override_key else value
                for key, value in override_items
            }
        ]
    else:
        profile = _guidellm_profile_mapping(iteration_args)
        profile[field] = load_value
        iteration_args["profile"] = profile
    return iteration_args


def _has_multiturn_expression(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, dict):
        return any(_has_multiturn_expression(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_multiturn_expression(item) for item in value)
    return "*concurrency" in str(value).lower()


def _multiturn_mode_enabled(benchmark_args: dict[str, Any]) -> bool:
    return _has_multiturn_expression(benchmark_args)


def run_guidellm_cli(
    target: str,
    model: str,
    benchmark_args: dict[str, Any],
    output_path: str = "benchmark_output.json",
    environment: dict[str, str] | None = None,
) -> tuple[str, str]:
    output_path_obj = Path(output_path)
    cmd = build_guidellm_v07_command(
        target=target,
        model=model,
        benchmark_args=benchmark_args,
        output_path=str(output_path_obj),
    )

    logger.info(f"Running guidellm command: {' '.join(cmd)}")

    console_log_path = str(
        output_path_obj.with_name(f"{output_path_obj.stem}_console.log")
    )

    try:
        with open(console_log_path, "w", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                cmd,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            for line in process.stdout:
                emit(line, end="")
                log_file.write(line)
                log_file.flush()

            return_code = process.wait()

            if return_code != 0:
                logger.error(f"Guidellm command failed with return code {return_code}")
                raise RuntimeError(
                    "guidellm benchmark command failed "
                    f"(exit code {return_code}); see {console_log_path}"
                )
            else:
                logger.info("Guidellm completed successfully")

        return str(output_path_obj), console_log_path

    except Exception as e:
        logger.error(f"Guidellm command failed: {e}")
        raise


def _pre_warmup_value(pre_warmup: Any, key: str, default: Any = None) -> Any:
    if pre_warmup is None:
        return default
    if isinstance(pre_warmup, dict):
        value = pre_warmup.get(key, default)
    else:
        value = getattr(pre_warmup, key, None)
        if value is None:
            value = getattr(pre_warmup, "args", {}).get(key, default)
    return default if value is None else value


def _pre_warmup_enabled(pre_warmup: Any) -> bool:
    return bool(_pre_warmup_value(pre_warmup, "enabled", False))


def _run_guidellm_pre_warmup(
    *,
    target: str,
    model: str,
    benchmark_args: dict[str, Any],
    output_dir: str,
    pre_warmup: Any,
    environment: dict[str, str] | None = None,
) -> tuple[str, str] | None:
    if not _pre_warmup_enabled(pre_warmup):
        return None

    load_value = _pre_warmup_value(pre_warmup, "rate")
    if load_value is None:
        raise BenchmarkExecutionError("GuideLLM pre-warmup requires a rate")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_json = f"{output_dir}/pre_warmup_output.json"
    warmup_args = _guidellm_args_for_load(benchmark_args, int(load_value))
    warmup_args.pop("warmup", None)
    for key, value in (
        pre_warmup.items()
        if isinstance(pre_warmup, dict)
        else getattr(pre_warmup, "args", {}).items()
    ):
        if key not in {"enabled", "rate"} and value is not None:
            warmup_args[key] = value
    warmup_constraints = warmup_args.get("constraint") or warmup_args.get("constraints")

    logger.info(
        "Running GuideLLM pre-warmup: load=%s, constraints=%s",
        load_value,
        warmup_constraints if warmup_constraints is not None else "not set",
    )
    return run_guidellm_cli(
        target=target,
        model=model,
        benchmark_args=warmup_args,
        output_path=output_json,
        environment=environment,
    )




def _run_and_process_benchmark(
    target: str,
    model: str,
    benchmark_args: dict[str, Any],
    output_dir: str,
    environment: dict[str, str] | None = None,
) -> tuple:
    """Helper to run guidellm and process results."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_json = f"{output_dir}/benchmark_output.json"

    json_path, console_log_path = run_guidellm_cli(
        target=target,
        model=model,
        benchmark_args=benchmark_args,
        output_path=output_json,
        environment=environment,
    )

    benchmarks = []
    if Path(json_path).exists():
        logger.info(f"Benchmark results saved to: {json_path}")
        with open(json_path, "r") as f:
            result_json = json.load(f)
        benchmarks = result_json.get("benchmarks", [])
        logger.info(f"Found {len(benchmarks)} benchmark results")
    else:
        raise FileNotFoundError(f"Benchmark output JSON not found: {json_path}")

    if not Path(console_log_path).exists():
        logger.warning(f"Console log not found: {console_log_path}")

    return json_path, console_log_path, benchmarks


def _initialize_replay_output(replay, output_dir):
    if replay is None:
        return
    output_path = Path(output_dir)
    replay_path = output_path / "replay"
    owned_paths = [
        replay_path,
        *(
            output_path / name
            for name in (
                "benchmark_output.json",
                "benchmark_output_console.log",
                "pre_warmup_output.json",
                "pre_warmup_output_console.log",
            )
        ),
    ]
    if any(path.exists() or path.is_symlink() for path in owned_paths):
        raise BenchmarkExecutionError(
            "deterministic replay requires fresh output: replay/ and benchmark "
            "or warmup result files must not already exist"
        )
    output_path.mkdir(parents=True, exist_ok=True)
    try:
        replay_path.mkdir()
    except FileExistsError as exc:
        raise BenchmarkExecutionError(
            "deterministic replay requires a fresh replay artifact directory"
        ) from exc


def _prepare_replay_run(
    *, replay, target_model, benchmark_args, pre_warmup, output_dir
):
    if replay is None:
        return None
    from .replay import prepare_replay

    if _multiturn_mode_enabled(benchmark_args):
        raise BenchmarkExecutionError("deterministic replay requires a single-turn run")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return prepare_replay(
        model=target_model,
        benchmark_args=benchmark_args,
        pre_warmup=pre_warmup,
        config=replay,
        output_dir=Path(output_dir),
    )


def _audit_replay_run(prepared, json_path, warmup_artifacts):
    if prepared is None:
        return None
    from .replay import audit_replay

    audit = audit_replay(
        prepared=prepared,
        benchmark_json_path=Path(json_path),
        warmup_json_path=Path(warmup_artifacts[0]) if warmup_artifacts else None,
    )
    if not audit.get("valid", False):
        reasons = audit.get("reasons") or audit.get("errors") or ["audit failed"]
        raise BenchmarkExecutionError(
            "deterministic replay validation failed: " + "; ".join(map(str, reasons))
        )
    return audit


def _audit_replay_warmup(prepared, warmup_artifacts):
    if prepared is None:
        return
    from .replay import audit_replay_warmup

    audit = audit_replay_warmup(
        prepared=prepared,
        warmup_json_path=Path(warmup_artifacts[0]) if warmup_artifacts else None,
    )
    if not audit.get("valid", False):
        reasons = audit.get("reasons") or ["warmup audit failed"]
        raise BenchmarkExecutionError(
            "deterministic replay warmup failed: " + "; ".join(map(str, reasons))
        )


def run_guidellm(
    target: str,
    model: str,
    benchmark_args: dict[str, Any],
    pre_warmup: Any = None,
    output_dir: str = "/benchmark-results",
    environment: dict[str, str] | None = None,
    replay: Any = None,
    before_replay_warmup: Any = None,
    on_measurement_start: Any = None,
) -> str:
    """Run GuideLLM and preserve the native result and console files."""
    _initialize_replay_output(replay, output_dir)
    prepared = _prepare_replay_run(
        replay=replay,
        target_model=model,
        benchmark_args=benchmark_args,
        pre_warmup=pre_warmup,
        output_dir=output_dir,
    )
    if prepared is not None:
        benchmark_args, pre_warmup = prepared.args, prepared.pre_warmup
        if before_replay_warmup is not None:
            before_replay_warmup()
    load_values = _guidellm_load_values(benchmark_args)
    load_values_text = _rates_to_string(load_values)
    logger.info(
        "Starting benchmark for load values: "
        f"{load_values_text if load_values_text is not None else 'not set'}"
    )
    logger.info(f"Results will be saved to: {output_dir}")

    multiturn_mode = _multiturn_mode_enabled(benchmark_args)
    if multiturn_mode and not load_values:
        raise BenchmarkExecutionError(
            "multiturn benchmark requires profile load values to be set"
        )
    if multiturn_mode:
        logger.info(
            "Multiturn mode enabled - running separate commands per concurrency"
        )
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        warmup_artifacts = _run_guidellm_pre_warmup(
            target=target,
            model=model,
            benchmark_args=benchmark_args,
            output_dir=output_dir,
            pre_warmup=pre_warmup,
            environment=environment,
        )
        if on_measurement_start is not None:
            on_measurement_start()
        logger.info(f"Running {len(load_values)} separate benchmark commands")

        for load_value in load_values:
            concurrency = int(load_value)
            iteration_args = _guidellm_args_for_load(benchmark_args, concurrency)

            logger.info(f"Starting benchmark for concurrency={concurrency}")
            logger.info(f"  Parsed benchmark args: {iteration_args}")

            output_json = f"{output_dir}/benchmark_output_rate_{concurrency}.json"
            json_path, console_log_path = run_guidellm_cli(
                target=target,
                model=model,
                benchmark_args=iteration_args,
                output_path=output_json,
                environment=environment,
            )

            benchmarks = []
            if Path(json_path).exists():
                logger.info(f"Benchmark results saved to: {json_path}")
                with open(json_path, "r") as f:
                    result_json = json.load(f)
                benchmarks = result_json.get("benchmarks", [])
                logger.info(f"Found {len(benchmarks)} benchmark results")
            else:
                raise FileNotFoundError(f"Benchmark output JSON not found: {json_path}")

            for i, benchmark in enumerate(benchmarks):
                metrics = extract_metrics_from_benchmark(benchmark)
                if metrics:
                    logger.info(
                        f"Benchmark {i + 1} metrics for concurrency={concurrency}: "
                        f"{json.dumps(metrics, indent=2)}"
                    )

            if Path(console_log_path).exists():
                logger.info(f"Console log saved to: {console_log_path}")

        logger.info(
            "Multiturn benchmarks completed. Visualization report generation skipped."
        )
        return output_dir

    warmup_artifacts = _run_guidellm_pre_warmup(
        target=target,
        model=model,
        benchmark_args=benchmark_args,
        output_dir=output_dir,
        pre_warmup=pre_warmup,
        environment=environment,
    )
    _audit_replay_warmup(prepared, warmup_artifacts)

    if on_measurement_start is not None:
        on_measurement_start()
    json_path, console_log_path, benchmarks = _run_and_process_benchmark(
        target=target,
        model=model,
        benchmark_args=benchmark_args,
        output_dir=output_dir,
        environment=environment,
    )

    _audit_replay_run(prepared, json_path, warmup_artifacts)

    for i, benchmark in enumerate(benchmarks):
        metrics = extract_metrics_from_benchmark(benchmark)
        if metrics:
            logger.info(f"Benchmark {i + 1} metrics: {json.dumps(metrics, indent=2)}")

    if Path(console_log_path).exists():
        logger.info(f"Console log saved to: {console_log_path}")

    return json_path
