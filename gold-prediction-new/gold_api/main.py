"""Select the FastAPI application at process startup."""
from gold_contracts.serving_stack import selected_stack

if selected_stack() == "v2":
    from gold_api.app_latest import app_latest as app
else:
    from gold_api.app_legacy import app_legacy as app
