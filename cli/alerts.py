"""Alerting: red banner plus an audible beep when a covert channel is suspected."""
import os
import sys

RED_BG = "\033[41;97;1m"
RESET = "\033[0m"


def beep():
    """Audible alert. Uses winsound on Windows, the terminal bell elsewhere."""
    try:
        import winsound
        winsound.Beep(1000, 300)
    except ImportError:
        sys.stdout.write("\a")
        sys.stdout.flush()


def alert(message, sound=True):
    os.system("")  # enables ANSI colours in Windows terminals
    bar = " " * (len(message) + 4)
    print(f"{RED_BG}{bar}{RESET}")
    print(f"{RED_BG}  {message}  {RESET}")
    print(f"{RED_BG}{bar}{RESET}")
    if sound:
        beep()
