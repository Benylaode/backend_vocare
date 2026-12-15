import os


class Config:
    _raw_db_url = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://postgres:vocare123@localhost:5432/vocare",
    )
    if _raw_db_url.startswith("postgresql+psycopg://"):
        _raw_db_url = _raw_db_url.replace("postgresql+psycopg://", "postgresql+psycopg2://", 1)
    elif _raw_db_url.startswith("postgresql://"):
        _raw_db_url = _raw_db_url.replace("postgresql://", "postgresql+psycopg2://", 1)
    SQLALCHEMY_DATABASE_URI = _raw_db_url
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SECRET_KEY = os.getenv("SECRET_KEY", "vocarecare")
    JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "vocarecare_jwt")
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024
