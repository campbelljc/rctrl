# rctrl

"""Launch OpenRCT2 with a Linux parent-death signal."""

import argparse
import ctypes
import os
import signal


PR_SET_PDEATHSIG = 1


def install_parent_death_signal(expected_parent_pid):
    """Arrange for Linux to kill this process when its Ray worker exits."""
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
    if result != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))
    if os.getppid() != expected_parent_pid:
        raise RuntimeError(
            f"Parent exited before OpenRCT2 guard setup: "
            f"expected {expected_parent_pid}, found {os.getppid()}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("executable")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    install_parent_death_signal(args.parent_pid)
    os.execv(args.executable, [args.executable, *args.arguments])


if __name__ == "__main__":
    main()
