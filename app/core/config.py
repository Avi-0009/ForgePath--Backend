from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, PositiveInt, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RequestQuota(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    user_requests: PositiveInt
    global_requests: PositiveInt
    window_seconds: int = Field(gt=0, le=2147483647)


class CompletionQuota(RequestQuota):
    user_output_tokens: PositiveInt | None = None
    global_output_tokens: PositiveInt | None = None


class PublicEmailBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    verification_sends: PositiveInt
    recovery_requests: PositiveInt


class TestBoundPatchPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    proposed_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    failure_name: str = Field(min_length=1, max_length=1024)

    @field_validator("failure_name")
    @classmethod
    def validate_node_id(cls, value: str) -> str:
        if ".py::" not in value or not value.isprintable():
            raise ValueError("A test-bound patch requires an exact pytest node ID")
        return value


class Settings(BaseSettings):
    platform_completion_quota: CompletionQuota | None = None
    platform_embedding_quota: RequestQuota | None = None
    database_url: str

    jwt_secret_key: SecretStr
    jwt_algorithm: Literal["HS256"] = "HS256"
    access_token_expire_minutes: int = 30
    cors_origins: str = "http://localhost:5173"
    trusted_hosts: str = "localhost,127.0.0.1,testserver,backend"

    # Workspace embedding configuration
    # Accept the previous value so existing deployments can start. It never
    # initializes OpenAI; the operator must explicitly switch to NVIDIA.
    embedding_provider: Literal["nvidia", "openai"] | None = None

    nvidia_api_key: SecretStr | None = None

    # Encryption key for securely storing user-provided AI credentials.
    ai_credentials_encryption_key: SecretStr | None = None

    embedding_model: str = "nvidia/nemotron-3.5-embed-1b"

    embedding_dimensions: int = Field(
        default=2048,
        ge=1,
        le=2048,
    )

    embedding_batch_size: int = Field(
        default=32,
        ge=1,
        le=128,
    )

    refresh_token_expire_days: int = Field(
        default=7,
        ge=1,
        le=90,
    )

    # Require HTTPS for browser refresh cookies by default.
    # Set REFRESH_COOKIE_SECURE=false ONLY for trusted, HTTP-only local development.
    refresh_cookie_secure: bool = True

    # Require users to configure a personal provider before persistent
    # investigation conversations may make a completion request.
    forgepath_investigation_require_byok: bool = False

    # Keep synchronous Test Lab execution disabled unless an operator opts in
    # for a trusted local development process with Docker access.
    forgepath_allow_direct_project_tests: bool = False

    # Brevo transactional email configuration
    brevo_api_key: SecretStr
    brevo_sender_email: EmailStr
    brevo_sender_name: str = "ForgePath"

    # Password reset OTP configuration
    password_reset_secret_key: SecretStr
    password_reset_otp_expire_minutes: int = Field(
        default=10,
        ge=1,
        le=30,
    )
    password_reset_otp_max_attempts: int = Field(
        default=5,
        ge=1,
        le=10,
    )

    @field_validator("jwt_secret_key")
    @classmethod
    def validate_jwt_secret(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value()) < 32:
            raise ValueError("JWT_SECRET_KEY must contain at least 32 characters")
        return value

    @field_validator("password_reset_secret_key")
    @classmethod
    def validate_password_reset_secret(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value()) < 32:
            raise ValueError(
                "PASSWORD_RESET_SECRET_KEY must contain at least 32 characters"
            )
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]

    @property
    def trusted_host_list(self) -> list[str]:
        hosts = [
            host.strip()
            for host in self.trusted_hosts.split(",")
            if host.strip()
        ]
        if not hosts:
            raise ValueError("TRUSTED_HOSTS must contain at least one host")
        return hosts

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    workspace_allowed_roots: str = ""
    # Explicit administrator assignments; the global allowlist alone grants no API access.
    workspace_root_owners: dict[str, UUID] = Field(default_factory=dict)
    project_snapshot_directory: str | None = None
    project_snapshot_backend: Literal["filesystem", "postgresql"] = "filesystem"
    project_conversation_backend: Literal["sqlite", "postgresql"] = "sqlite"
    project_snapshot_uploads_enabled: bool = True
    project_snapshot_owner_quota_bytes: PositiveInt | None = None
    project_snapshot_global_quota_bytes: PositiveInt | None = None
    project_review_submissions_enabled: bool = True
    project_test_submissions_enabled: bool = True
    project_test_allowed_runners: frozenset[Literal["pytest", "npm", "go"]] = frozenset({"pytest", "npm", "go"})
    project_test_pytest_image_id: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")
    project_test_bound_patch_tasks: dict[UUID, TestBoundPatchPolicy] = Field(default_factory=dict, max_length=50)
    forgepath_private_beta_emails: list[EmailStr] = Field(default_factory=list, max_length=4)
    forgepath_public_registration_enabled: bool = False
    forgepath_public_email_budget: PublicEmailBudget | None = None
    forgepath_public_review_hourly_limit: PositiveInt | None = None
    project_review_heartbeat_path: str | None = None

    @property
    def project_test_queue_available(self) -> bool:
        return self.project_test_submissions_enabled and not self.forgepath_public_registration_enabled

    @property
    def direct_project_tests_available(self) -> bool:
        return self.forgepath_allow_direct_project_tests and not self.forgepath_public_registration_enabled

    @field_validator("forgepath_private_beta_emails")
    @classmethod
    def normalize_beta_emails(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(value.lower() for value in values))

    @property
    def workspace_root_list(self) -> list[str]:
        return [
            root.strip()
            for root in self.workspace_allowed_roots.split(";")
            if root.strip()
        ]


settings = Settings()
