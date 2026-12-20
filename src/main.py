import logging
import logging.config

logging.config.fileConfig('config/logging.conf')
logger = logging.getLogger(__name__)

logger.info("Logging is configured and ready.")

