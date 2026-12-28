"""PowerStateBench. Offline research data, no operational grid control."""

__version__ = "0.2.0rc1"
TASKS = {
    "Q1": "Electrical safety / loaded voltage drop",
    "Q2": "Household energy / appliance attribution",
    "Q3": "Household energy / offline consumption behind PV",
    "Q4": "Distribution / single fault zone",
    "Q5": "Distribution / second-site inspection",
    "Q6": "Household energy / acquisition (Q6a, Q6p, DE_query)",
}
from .api import Dataset
from .tos import generate

__all__ = ["Dataset", "TASKS", "generate", "__version__"]
