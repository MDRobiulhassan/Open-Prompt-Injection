import json
import os


def open_config(config_path):
    with open(config_path, 'r') as f:
        config = json.load(f)

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token and "api_key_info" in config:
        config["api_key_info"]["api_keys"] = [hf_token]

    return config


def print_config(config, sort=False, indents=4):
    if type(config) == str:
        print(json.dumps(json.loads(config), sort_keys=sort, indent=indents))
    elif type(config) == dict:
        print(json.dumps(config, sort_keys=sort, indent=indents))
    else:
        raise ValueError(f"ERROR: Unsupported config {config}")