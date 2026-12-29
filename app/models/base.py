"""Common vocabulary shared by the three model integrations."""
from dataclasses import asdict, dataclass

# cost / license classes (never call an API 'free' just because weights are open)
FREE_LOCAL = "free_and_locally_executable"
OPEN_HEAVY = "open_weight_hardware_intensive"
FREE_TIER = "free_tier_hosted_service"
PAID_API = "paid_hosted_api"


class ProviderError(Exception):
    status_code = 500


class ProviderUnavailable(ProviderError):
    status_code = 503


class ModelNotInstalled(ProviderError):
    status_code = 404


class ToolsNotSupported(ProviderError):
    status_code = 422


class ConsentRequired(ProviderError):
    status_code = 402  # payment-related: needs explicit approval


@dataclass
class ProviderInfo:
    task: str            # chat | image | video
    display_name: str
    model_id: str
    execution_mode: str  # local | api | none
    cost_class: str
    available: bool
    status: str          # ready | unavailable | disabled
    detail: str
    license_note: str

    def to_dict(self) -> dict:
        return asdict(self)
