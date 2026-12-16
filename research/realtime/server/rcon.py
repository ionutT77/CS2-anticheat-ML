"""Minimal Source RCON client, to send commands to the local CS2 server from a terminal.

    python realtime/server/rcon.py                 # interactive: type commands, empty line or Ctrl+C exits
    python realtime/server/rcon.py status          # one command
Password: RCON_PASSWORD environment variable, otherwise asked for (not echoed).
"""
import argparse
import getpass
import os
import socket
import struct

AUTH, EXEC, AUTH_RESPONSE = 3, 2, 2


def pack(req_id, kind, body):
    payload = struct.pack('<ii', req_id, kind) + body.encode() + b'\x00\x00'
    return struct.pack('<i', len(payload)) + payload


def read_packet(sock):
    size = struct.unpack('<i', _recv(sock, 4))[0]
    data = _recv(sock, size)
    req_id, kind = struct.unpack('<ii', data[:8])
    return req_id, kind, data[8:-2].decode(errors='replace')


def _recv(sock, n):
    buf = b''
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError('server closed the RCON connection')
        buf += chunk
    return buf


def connect(host, port, password):
    sock = socket.create_connection((host, port), timeout=5)
    sock.sendall(pack(1, AUTH, password))
    while True:  # the server may send an empty response packet before the auth result
        req_id, kind, _ = read_packet(sock)
        if kind == AUTH_RESPONSE:
            if req_id == -1:
                raise PermissionError('wrong RCON password')
            return sock


def run(sock, command):
    sock.sendall(pack(2, EXEC, command))
    parts = []
    sock.settimeout(0.5)
    # shortcut: collects reply packets until 0.5 s of silence; enough for console commands, slow replies may be cut
    try:
        while True:
            parts.append(read_packet(sock)[2])
    except socket.timeout:
        pass
    finally:
        sock.settimeout(5)
    return ''.join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', nargs='*')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=27015)
    args = parser.parse_args()
    password = os.environ.get('RCON_PASSWORD') or getpass.getpass('RCON password: ')
    sock = connect(args.host, args.port, password)
    if args.command:
        print(run(sock, ' '.join(args.command)))
        return
    try:
        while command := input('rcon> ').strip():
            print(run(sock, command))
    except (KeyboardInterrupt, EOFError):
        pass


if __name__ == '__main__':
    main()
