"""103_add_github_copilot_to_litellmprovider_enum

Revision ID: 103
Revises: 102
Create Date: 2026-03-02

Adds GITHUB_COPILOT to the LiteLLMProvider enum for GitHub Copilot CLI SDK integration.
"""

from alembic import op

revision = "103"
down_revision = "102"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("COMMIT")
    op.execute("ALTER TYPE litellmprovider ADD VALUE IF NOT EXISTS 'GITHUB_COPILOT'")


def downgrade() -> None:
    pass
