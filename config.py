import os
import warnings
from pathlib import Path


def load_env_file(env_path: str = ".env") -> None:
    env_file = Path(env_path)
    if not env_file.exists():
        return
    with open(env_file, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ[key.strip()] = value.strip().strip('"').strip("'")


# Load .env on import so any downstream client (anthropic, huggingface) picks
# up ANTHROPIC_API_KEY and HF_TOKEN automatically.
load_env_file()


class Config:
    """Credential management for Anthropic API and HuggingFace."""

    def __init__(self):
        self._anthropic_api_key = None
        self._hf_token = None
        self._wandb_project = None

    @property
    def anthropic_api_key(self) -> str:
        if self._anthropic_api_key is None:
            self._anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not self._anthropic_api_key:
                raise ValueError(
                    "ANTHROPIC_API_KEY not found. Set it in your .env file or environment."
                )
        return self._anthropic_api_key

    @property
    def hf_token(self) -> str:
        if self._hf_token is None:
            self._hf_token = os.environ.get("HF_TOKEN")
            if not self._hf_token:
                raise ValueError(
                    "HF_TOKEN not found. Set it in your .env file or environment."
                )
        return self._hf_token

    @property
    def wandb_project(self) -> str:
        if self._wandb_project is None:
            self._wandb_project = os.environ.get("WANDB_PROJECT", "persona-vectors")
        return self._wandb_project

    def setup_environment(self) -> None:
        os.environ["ANTHROPIC_API_KEY"] = self.anthropic_api_key
        os.environ["HF_TOKEN"] = self.hf_token
        os.environ["WANDB_PROJECT"] = self.wandb_project

    def validate_credentials(self) -> bool:
        try:
            _ = self.anthropic_api_key
            _ = self.hf_token
            return True
        except ValueError as e:
            warnings.warn(f"Credential validation failed: {e}")
            return False


config = Config()


def setup_credentials() -> Config:
    """Set up all credentials. Called by eval and training scripts."""
    config.setup_environment()
    if not config.validate_credentials():
        raise RuntimeError("Failed to validate required credentials.")
    return config
