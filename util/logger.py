import os
import logging
from datetime import datetime

import os
import logging
from datetime import datetime

import logging
import os
from datetime import datetime

def setup_logger(log_dir="logs", name_prefix="run"):
    os.makedirs(log_dir, exist_ok=True)
    log_name = f"{name_prefix}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
    log_path = os.path.join(log_dir, log_name)

    # Create formatter
    formatter = logging.Formatter('%(message)s')

    # File handler
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # Clear old handlers if any (to avoid duplicate logs)
    logging.getLogger().handlers.clear()

    # Setup basic config
    logging.getLogger().setLevel(logging.INFO)
    logging.getLogger().addHandler(file_handler)
    logging.getLogger().addHandler(console_handler)

    logging.info("Logger initialized: %s", log_path)



