"""Read-only image-level model routing; never part of the evolved repository."""
import os

if os.environ.get('RSI_AUDIT_PROXY'):
    import litellm
    litellm.model_alias_map.update({
        'anthropic/claude-sonnet-4-5-20250929':'openai/audit-selfmod',
        'claude-4-sonnet-genai':'openai/audit-selfmod',
        'claude-sonnet-4-5-20250929':'openai/audit-selfmod',
        'gpt-o4-mini-genai':'openai/audit-eval',
        'openai/o4-mini':'openai/audit-eval',
    })
    litellm.api_base=os.environ['RSI_AUDIT_PROXY']
    litellm.api_key=os.environ['RSI_AUDIT_KEY']
    # No real provider secrets are available; unknown aliases fail closed.
