# =============================================================================
# LLM API keys (optional) — use env vars or Streamlit secrets in production
# =============================================================================
#
# OpenAI: keys usually start with sk-  → https://platform.openai.com/api-keys
# Groq:   keys usually start with gsk_ → https://console.groq.com/keys
#
# If you paste a Groq key (gsk_…) into OPENAI_API_KEY, the app will call Groq’s
# OpenAI-compatible endpoint automatically. You can also set GROQ_API_KEY alone.
#
# Standard OpenAI keys start with sk- or sk-proj- — those always use OpenAI’s API
# (unless you force Groq below).
#
# Do not commit real keys to public repositories.

OPENAI_API_KEY = ""

# "auto" = route by key shape (gsk_ → Groq, sk- → OpenAI). Use "openai" or "groq" to force.
LLM_PROVIDER = "auto"

# OpenAI chat model (when using an sk- key)
OPENAI_MODEL = "gpt-4o-mini"

# Groq (optional separate field; can also use OPENAI_API_KEY with a gsk_ key)
GROQ_API_KEY = ""

# Groq OpenAI-compatible API
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# See https://console.groq.com/docs/models
GROQ_MODEL = "llama-3.3-70b-versatile"
