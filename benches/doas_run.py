#!/usr/bin/env python3
import os, pty, select, sys, subprocess

def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: doas_run.py <cmd> [args...]")
    password = os.environ.get("DOAS_PASS")
    if not password:
        sys.exit("DOAS_PASS environment variable must be set")
    cmd = ["doas"] + sys.argv[1:]

    pid, fd = pty.fork()
    if pid == 0:
        os.execvp("doas", cmd)

    sent_pw = False
    buf = b""
    while True:
        r, _, _ = select.select([fd], [], [], 0.2)
        if fd in r:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            if not sent_pw and b"password:" in buf.lower():
                os.write(fd, (password + "\n").encode())
                sent_pw = True
        else:
            wpid, status = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                sys.exit(os.waitstatus_to_exitcode(status))

    _, status = os.waitpid(pid, 0)
    sys.exit(os.waitstatus_to_exitcode(status))

if __name__ == "__main__":
    main()
