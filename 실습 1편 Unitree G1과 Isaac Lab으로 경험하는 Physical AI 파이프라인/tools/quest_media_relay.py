#!/usr/bin/env python3
"""Restricted LAN UDP <-> SSH <-> loopback UDP fallback for CloudXR media.

TCP head-of-line blocking can increase latency; this is a diagnostic fallback,
not a replacement for a working direct UDP path. No extra cloud port is opened.
"""
import argparse
import ipaddress
import os
from pathlib import Path
import selectors
import shlex
import socket
import struct
import subprocess
import sys
import threading
import time


def write_frame(fd, payload):
    data = memoryview(struct.pack('!I', len(payload)) + payload)
    while data:
        count = os.write(fd, data)
        data = data[count:]


def frames(buffer, chunk):
    buffer.extend(chunk)
    result = []
    while len(buffer) >= 4:
        size = struct.unpack('!I', buffer[:4])[0]
        if size > 65507:
            raise ValueError('Invalid UDP frame length')
        if len(buffer) < 4 + size:
            break
        result.append(bytes(buffer[4:4 + size]))
        del buffer[:4 + size]
    return result


def pump(sock, input_fd, output_fd, *, quest_ip=None, process=None):
    selector = selectors.DefaultSelector()
    selector.register(input_fd, selectors.EVENT_READ, 'ssh')
    buffer = bytearray()
    peer = None
    incoming = outgoing = dropped = 0
    last_report = time.monotonic()
    stop = threading.Event()
    worker_errors = []
    if quest_ip is None:
        write_frame(output_fd, b'')  # Ready handshake, not a UDP datagram.

    def forward_udp():
        # A congested video write must not stop the opposite direction from
        # reading controller/pose packets. TCP loss still causes HOL blocking.
        nonlocal peer, incoming, dropped
        reader = selectors.DefaultSelector()
        reader.register(sock, selectors.EVENT_READ)
        try:
            while not stop.is_set():
                if not reader.select(0.2):
                    continue
                try:
                    packet, address = sock.recvfrom(65535)
                except ConnectionRefusedError:
                    continue
                if quest_ip:
                    if address[0] != quest_ip:
                        dropped += 1
                        continue
                    peer = address
                    incoming += 1
                write_frame(output_fd, packet)
        except OSError as error:
            if not stop.is_set():
                worker_errors.append(error)
                stop.set()
        finally:
            reader.close()

    worker = threading.Thread(target=forward_udp, daemon=True)
    worker.start()
    try:
        while not stop.is_set() and (process is None or process.poll() is None):
            for key, _ in selector.select(1):
                if key.data == 'ssh':
                    chunk = os.read(input_fd, 262144)
                    if not chunk:
                        return
                    for packet in frames(buffer, chunk):
                        if not packet:
                            if quest_ip:
                                print('SSH media relay READY', flush=True)
                            continue
                        if quest_ip is None:
                            try:
                                sock.send(packet)
                            except ConnectionRefusedError:
                                pass  # CloudXR binds its media socket on Connect.
                        elif peer:
                            sock.sendto(packet, peer)
                            outgoing += 1
            if quest_ip and time.monotonic() - last_report >= 10:
                print(f'packets Quest->server={incoming} server->Quest={outgoing} rejected={dropped}', flush=True)
                last_report = time.monotonic()
        if worker_errors:
            raise worker_errors[0]
    finally:
        stop.set()
        worker.join(timeout=0.5)
        selector.close()


def ssh_args(host, command):
    # Do not share a TCP connection/window with rsync, terminal logs or builds.
    return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
            '-o', 'ControlMaster=no', '-o', 'ControlPath=none',
            '-o', 'Compression=no', '-o', 'ClearAllForwardings=yes',
            '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=2',
            host, command]


def private_ipv4(value):
    address = ipaddress.IPv4Address(value)
    if not address.is_private or address.is_loopback or address.is_unspecified:
        raise argparse.ArgumentTypeError('Use a specific private LAN IPv4 address')
    return str(address)


def port(value):
    number = int(value)
    if not 1024 <= number <= 65535:
        raise argparse.ArgumentTypeError('Use an unprivileged port: 1024..65535')
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remote', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--ssh-host')
    parser.add_argument('--bind-ip', type=private_ipv4)
    parser.add_argument('--quest-ip', type=private_ipv4)
    parser.add_argument('--listen-port', type=port, default=47998)
    parser.add_argument('--remote-port', type=port, default=47998)
    args = parser.parse_args()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        if args.remote:
            sock.connect(('127.0.0.1', args.remote_port))
            pump(sock, sys.stdin.fileno(), sys.stdout.fileno())
            return
        if not args.ssh_host or args.ssh_host.startswith('-') or not args.bind_ip or not args.quest_ip:
            parser.error('--ssh-host, --bind-ip and --quest-ip are required')
        sock.bind((args.bind_ip, args.listen_port))
        command = shlex.join(['python3', '-u', '-c', Path(__file__).read_text(),
                              '--remote', '--remote-port', str(args.remote_port)])
        proc = subprocess.Popen(ssh_args(args.ssh_host, command),
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        print(f'Quest-only UDP {args.bind_ip}:{args.listen_port}; allowed source {args.quest_ip}', flush=True)
        try:
            pump(sock, proc.stdout.fileno(), proc.stdin.fileno(), quest_ip=args.quest_ip, process=proc)
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=5)
        if proc.returncode:
            raise SystemExit(proc.returncode)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
