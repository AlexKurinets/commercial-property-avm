"""Test fixtures: a real PostGIS database seeded once per session with the small test world.

Set TEST_DATABASE_URL to a throwaway database; the suite drops and recreates every table in it.
"""
import os

import pytest

TEST_DB = os.environ.get("TEST_DATABASE_URL", "postgresql://avm:avm@localhost:5583/avm_test")
os.environ["AVM_DATABASE_URL"] = TEST_DB
os.environ.setdefault("AVM_TODAY", "2024-12-31")
os.environ.setdefault("AVM_RATE_LIMIT_PER_MINUTE", "1000")

from fastapi.testclient import TestClient  # noqa: E402

from avm import db  # noqa: E402
from avm.pipedrive import PipedriveClient  # noqa: E402
from avm.synth import TEST_WORLD, build_world  # noqa: E402
from mockpipedrive.app import app as mock_app  # noqa: E402


@pytest.fixture(scope="session")
def mock_http():
    return TestClient(mock_app, base_url="http://mock")


@pytest.fixture(scope="session")
def client(mock_http):
    return PipedriveClient("http://mock", "dev-pipedrive-token", http=mock_http)


@pytest.fixture(scope="session")
def world():
    return build_world(TEST_WORLD)


@pytest.fixture(scope="session")
def seeded(client):
    from avm.backtest import VARIANTS  # noqa: F401
    from avm.cli import cmd_backtest_conn
    from avm.simulate import Sim
    with db.connect(TEST_DB) as conn:
        out = Sim(conn, TEST_WORLD, client, deliver_webhooks_inline=True, log=lambda m: None).run()
        ab = cmd_backtest_conn(conn, TEST_WORLD)
    return {"run": out, "ablations": ab}


@pytest.fixture()
def conn(seeded):
    c = db.connect(TEST_DB)
    yield c
    c.close()


@pytest.fixture()
def snap(conn):
    from avm.features import Snapshot
    return Snapshot.load(conn)


@pytest.fixture()
def engine(conn, snap):
    from avm.valuation import Engine
    return Engine.load_live(conn, snap)
