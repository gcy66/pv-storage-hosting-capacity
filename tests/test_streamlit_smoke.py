from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


APP_FILES = [Path("app/Home.py"), *sorted(Path("app/pages").glob("*.py"))]


@pytest.mark.parametrize("app_file", APP_FILES, ids=lambda path: path.name)
def test_streamlit_page_loads_without_exception(app_file: Path) -> None:
    app = AppTest.from_file(str(app_file)).run(timeout=120)
    assert not app.exception

