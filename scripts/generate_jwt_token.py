"""Mint a JWT for local API testing, signed with JWT_SECRET_KEY from the environment.

    JWT_SECRET_KEY=... python scripts/generate_jwt_token.py --user-id alice --tenant-id acme
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.routes.v1.auth import create_access_token  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a JWT for API testing")
    parser.add_argument("--user-id", default="test_user")
    parser.add_argument("--tenant-id", default="default_tenant")
    parser.add_argument("--minutes", type=int, default=None, help="Lifetime in minutes")
    args = parser.parse_args()

    if not os.environ.get("JWT_SECRET_KEY"):
        # Settings would fall back to a random per-process secret the API won't share.
        sys.exit("JWT_SECRET_KEY is not set; the API would not accept this token.")

    token = create_access_token(args.user_id, args.tenant_id, expires_minutes=args.minutes)
    print(token)
    print(
        f'\ncurl -H "Authorization: Bearer {token}" http://localhost:8000/v1/memories/<id>',
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
