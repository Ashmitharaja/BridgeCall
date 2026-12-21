import os
import tempfile

# Before server.app is imported: no model loading, a throwaway key database, known admin token.
os.environ.setdefault("ENABLE_INFERENCE", "0")
os.environ["KEYS_DB"] = os.path.join(tempfile.mkdtemp(), "keys.db")
os.environ["ADMIN_TOKEN"] = "test-admin"
os.environ["API_KEYS"] = "env-test-key"
