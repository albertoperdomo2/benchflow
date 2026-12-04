
from benchflow.reporting import aiperf


def test_reads_aiperf_012_model_and_dataset_schema() -> None:
    runs_data = [
        {
            "summary": {
                "input_config": {
                    "models": {"items": [{"name": "thinkingmachines/Inkling-NVFP4"}]},
                    "datasets": [
                        {
                            "dataset": "weka_hf",
                            "hf_weka_dataset": ("semianalysisai/cc-traces-weka-062126"),
                        }
                    ],
                }
            }
        }
    ]

    assert aiperf._comparison_model_name(runs_data) == (
        "thinkingmachines/Inkling-NVFP4"
    )
    assert aiperf._comparison_dataset_label(runs_data) == (
        "semianalysisai/cc-traces-weka-062126"
    )


def test_keeps_legacy_aiperf_model_and_dataset_schema() -> None:
    runs_data = [
        {
            "summary": {
                "input_config": {
                    "endpoint": {"model_names": ["legacy/model"]},
                    "input": {"public_dataset": "legacy-dataset"},
                }
            }
        }
    ]

    assert aiperf._comparison_model_name(runs_data) == "legacy/model"
    assert aiperf._comparison_dataset_label(runs_data) == "legacy-dataset"


def test_falls_back_to_mlflow_model_and_dataset_metadata() -> None:
    runs_data = [
        {
            "summary": {"input_config": {}},
            "model": "fallback/model",
            "public_dataset": "weka_hf",
            "hf_weka_dataset": "org/exact-weka-corpus",
        }
    ]

    assert aiperf._comparison_model_name(runs_data) == "fallback/model"
    assert aiperf._comparison_dataset_label(runs_data) == "org/exact-weka-corpus"
