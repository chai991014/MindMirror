import os
import sys
from datetime import datetime


class DualLogger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def setup_logger(output_dir, file_name):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(output_dir, exist_ok=True)
    log_file_path = os.path.join(output_dir, f"log_{file_name}_{timestamp}.txt")
    sys.stdout = DualLogger(log_file_path)
    return log_file_path
