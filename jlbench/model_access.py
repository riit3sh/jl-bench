"""Can this Hugging Face model be downloaded at all? Answer in seconds, before
paying for a GPU and a cold start.

Adapted from RunPod worker-vllm src/model_preflight.py (MIT, see
THIRD_PARTY_NOTICES.md). Same rule as the original: only a definitive answer
from the Hub fails the check; a timeout or 5xx lets you proceed.
"""

from __future__ import annotations

from typing import Optional

from huggingface_hub import HfApi
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from jlbench import startup_errors

TIMEOUT_S = 15.0


def check_model_access(model: str, revision: Optional[str] = None, token: Optional[str] = None) -> Optional[str]:
    """Return an actionable error message, or None if the model looks fetchable."""
    try:
        api = HfApi(token=token)
        info = api.model_info(model, revision=revision, timeout=TIMEOUT_S)
        if getattr(info, "gated", False):
            api.auth_check(model)  # gated repos show metadata publicly; check file access
    except GatedRepoError:
        return startup_errors.gated_message(model) + " On Jarvislabs: jl deploy create ... --env HF_TOKEN=<token>"
    except RevisionNotFoundError:
        return startup_errors.revision_not_found_message(model, revision or "main")
    except RepositoryNotFoundError:
        return startup_errors.not_found_message(model)
    except HfHubHTTPError as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in (401, 403):
            return startup_errors.gated_message(model)
        return None
    except Exception:  # network trouble: don't block, the deploy will tell us
        return None
    return None
