from pathlib import Path

from catmining.multiturn import extract

from pyrolysis_data_extract.prompts import apply_catminer_prompts


def run_catminer(
    source_dir: str,
    client,
    config: dict,
    record_path: str
):
    """
    Run the original CatMiner multi-turn extraction workflow.
    """

    extraction_config = config["extraction"]

    # Apply the custom feedstock prompt before extraction.
    apply_catminer_prompts()

    target_properties = extraction_config["target_properties"]

    target_conditions = extraction_config["target_conditions"]

    required_prop_phrases = (
        extraction_config["required_prop_phrases"]
    )

    sp_paths = extraction_config["sp_paths"]

    Path(record_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    extract(
        source_dir=str(source_dir) + "/",
        client=client,

        target_properties=target_properties,
        target_conditions=target_conditions,

        model_type=extraction_config["model_type"],

        sp_paths=sp_paths,

        required_prop_phrases=required_prop_phrases,

        sysprompt=extraction_config["sysprompt"],
        followup=extraction_config["followup"],
        IPS=extraction_config["IPS"],
        chat=extraction_config["chat"],
        log_bool=extraction_config["log_bool"],

        record_path=record_path
    )

    return Path(record_path)