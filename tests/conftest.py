import os
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
_tmp = Path(tempfile.mkdtemp(prefix="licenseguard-test-"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_tmp / 'test.db').as_posix()}"
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(_tmp / 'mlflow.db').as_posix()}"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
os.environ["MIN_LABELS_FOR_SUPERVISED"] = "30"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def demo_db():
    """A small synthetic world written to a temporary database and scored once."""
    from licenseguard import db
    from licenseguard.generator.synthetic import generate_world
    from licenseguard.pipeline import run_pipeline

    engine = db.init_db(drop=True)
    world = generate_world(n_accounts=160, days=60, seed=11)
    db.write_df(world.accounts, "accounts", engine)
    db.write_df(world.licenses, "licenses", engine)
    db.write_df(world.environments.assign(created_at=world.as_of), "environments", engine)
    db.write_df(world.events, "events", engine, chunksize=20000)
    summary = run_pipeline(engine, log_mlflow=False)
    return {"engine": engine, "world": world, "summary": summary}
