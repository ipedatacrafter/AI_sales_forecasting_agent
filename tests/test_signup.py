"""Self sign-up helpers: each company gets its own key and is counted once."""
import pytest
from sqlalchemy import create_engine

from src.database.repository import count_tenants, create_schema, create_tenant, tenant_from_api_key


@pytest.fixture
def engine(tmp_path):
    e = create_engine(f"sqlite:///{tmp_path / 'signup.db'}")
    create_schema(e)
    return e


def test_new_company_gets_a_key_that_signs_in_only_to_its_own_tenant(engine):
    assert count_tenants(engine) == 0
    key_a = create_tenant(engine, "acme-1234", "Acme")
    key_b = create_tenant(engine, "beta-5678", "Beta")
    assert count_tenants(engine) == 2
    assert tenant_from_api_key(engine, key_a) == "acme-1234"
    assert tenant_from_api_key(engine, key_b) == "beta-5678"
    assert tenant_from_api_key(engine, key_a + "x") is None


def test_duplicate_company_id_is_refused(engine):
    create_tenant(engine, "acme-1234", "Acme")
    with pytest.raises(ValueError):
        create_tenant(engine, "acme-1234", "Acme again")
