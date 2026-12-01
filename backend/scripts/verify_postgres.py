"""
Connection verification script for AI Answer Sheet Evaluator — Supabase PostgreSQL.
Tests:
1. Validates DATABASE_URL configuration and URI formatting in .env
2. Establishes a secure connection to Supabase PostgreSQL
3. Queries PostgreSQL engine version
4. Initializes and verifies all 8 relational tables (non-destructive)
5. Protects credentials: password is NEVER displayed or logged
"""

import sys
from pathlib import Path
from urllib.parse import urlparse

# Add backend directory to path
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy import inspect, text
from app.config import settings
from app.database import engine, init_db


def _mask_url_safely(raw_url: str) -> str:
    """Safely mask credentials even if the URI contains extra '@' characters."""
    if "://" not in raw_url:
        return "<invalid-url>"
    scheme, rest = raw_url.split("://", 1)
    if "@" in rest:
        # Split on the LAST '@' so everything before it (credentials) is masked
        _, host_part = rest.rsplit("@", 1)
        return f"{scheme}://***:***@{host_part}"
    return raw_url


def verify_connection():
    print("=" * 70)
    print("AI Answer Sheet Evaluator — Supabase PostgreSQL Connection Verification")
    print("=" * 70)

    # 1. Check for placeholder or malformed URI
    raw_url = settings.DATABASE_URL.strip().strip('"\'')
    if (
        not raw_url
        or "PASTE_YOUR_SUPABASE" in raw_url
        or "your_password" in raw_url.lower()
        or "YOUR-PASSWORD" in raw_url
    ):
        print("\n❌ CONFIGURATION REQUIRED:")
        print("   DATABASE_URL in .env is still set to a placeholder.")
        print("   Please open .env and replace the placeholder with your actual")
        print("   Supabase connection string, then re-run this script.\n")
        sys.exit(1)

    # Check for common copy-paste / URL-encoding mistakes before connecting
    after_scheme = raw_url.split("://", 1)[-1]
    if raw_url.count("://") > 1 or "[" in after_scheme.rsplit("@", 1)[0]:
        print("\n❌ MALFORMED DATABASE_URL DETECTED:")
        print("   It looks like the connection string was pasted twice or still")
        print("   contains '[' or ']' brackets around the password.")
        print("   Expected format (no brackets, no extra spaces):")
        print("   DATABASE_URL=postgresql://postgres:YOUR_ENCODED_PASSWORD@db.<project-ref>.supabase.co:5432/postgres\n")
        sys.exit(1)

    if after_scheme.count("@") > 1:
        print("\n❌ UNESCAPED '@' IN PASSWORD DETECTED:")
        print("   Your database password contains an '@' symbol.")
        print("   In a PostgreSQL URI, '@' separates the password from the hostname.")
        print("   Please replace every '@' inside your password with '%40' (URL-encoded).\n")
        sys.exit(1)

    # 2. Display masked connection info
    safe_url = _mask_url_safely(str(engine.url))
    print(f"\n[Step 1] Connecting to target database:\n   {safe_url}")

    try:
        with engine.connect() as conn:
            result = conn.execute(text("SELECT version();")).scalar()
            print("\n[Step 2] Connected successfully!")
            print(f"   Server: {result.split(',')[0] if result else 'PostgreSQL'}")

    except Exception as e:
        print("\n❌ CONNECTION FAILED:")
        print("   Could not connect to PostgreSQL server.")
        print(f"   Error details: {e}")
        print("\n   Troubleshooting tips:")
        print("   1. Verify your password in DATABASE_URL in .env (URL-encode special characters like '@' -> '%40').")
        print("   2. Ensure the URL starts with 'postgresql://' or 'postgresql+psycopg2://'.")
        print("   3. If 'db.<ref>.supabase.co' is unreachable on IPv4 networks, use Supabase's Session Pooler URI (port 5432).")
        print("   4. Check that your Supabase project is active (not paused).")
        sys.exit(1)

    # 3. Verify / create tables safely
    print("\n[Step 3] Checking relational tables (non-destructive)...")
    init_db()

    inspector = inspect(engine)
    existing_tables = sorted(inspector.get_table_names())
    expected_tables = {
        "users",
        "baskets",
        "reference_documents",
        "answer_sheets",
        "evaluations",
        "teacher_overrides",
        "similarity_flags",
        "chat_messages",
    }

    missing = expected_tables - set(existing_tables)
    if missing:
        print(f"❌ Missing tables: {missing}")
        sys.exit(1)

    print(f"✅ Verified {len(existing_tables)} tables present in Supabase PostgreSQL:")
    for tbl in existing_tables:
        print(f"   • {tbl}")

    print("\n" + "=" * 70)
    print("🎉 SUPABASE POSTGRESQL CONNECTION & SCHEMA VERIFIED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    verify_connection()
