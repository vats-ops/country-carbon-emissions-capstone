from src.logging_config import get_logger


def test_logging(tmp_path):
    test_log = tmp_path / "test.log"

    logger = get_logger(
        name="test_logger",
        log_file=str(test_log)
    )

    logger.info("Unit test log message")

    assert test_log.exists()

    content = test_log.read_text(encoding="utf-8")
    assert "Unit test log message" in content