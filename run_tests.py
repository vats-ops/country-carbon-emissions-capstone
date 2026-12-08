
import pytest

if __name__ == "__main__":
    exit_code = pytest.main(["tests", "-v"])
    raise SystemExit(exit_code)
