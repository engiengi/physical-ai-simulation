#!/usr/bin/env python3
"""Translate Brev public port mappings into official CloudXR.js client fields."""
import argparse
import json
import socket
from pathlib import Path


def configuration(ports, resolve=False, resolve_signal=False):
    if isinstance(ports, dict):
        ports = ports.get("ports", [])
    selected = {}
    for dest, protocol in [(48322, "TCP"), (47998, "UDP")]:
        matches = [p for p in ports if int(p.get("destination_port", 0)) == dest
                   and p.get("protocol", "").upper() == protocol]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {protocol} mapping for destination {dest}")
        entry = matches[0]
        host, separator, port = entry["endpoint"].rpartition(":")
        if not separator or not host or not port.isdecimal() or not 1 <= int(port) <= 65535:
            raise ValueError(f"Invalid endpoint for destination {dest}")
        selected[dest] = (host, int(port))
    signal_host, signal_port = selected[48322]
    media_host, media_port = selected[47998]
    # SDK expects the replacement address in the ICE candidate; use an IPv4
    # from the published endpoint, not the VM's private address behind NAT.
    media_address = socket.gethostbyname(media_host) if resolve else media_host
    signal_address = socket.gethostbyname(signal_host) if resolve_signal else signal_host
    return {
        "client_url": "https://nvidia.github.io/IsaacTeleop/client/release-1.1.x/",
        "certificate_url": f"https://{signal_address}:{signal_port}/",
        "client_fields": {"Server IP": signal_address, "Port": signal_port,
                          "Device Profile": "Quest 3S", "Media Address": media_address,
                          "Media Port": media_port},
        "media_endpoint_hostname": media_host,
        "signal_endpoint_hostname": signal_host,
        "verified_headset_connection": False,
        "note": "HTTPS client Port is the PUBLIC WSS port (destination 48322), not the raw WS port 49100. Manual headset certificate acceptance and real tracking test are still required.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ports_json", type=Path)
    parser.add_argument("--resolve-media-ipv4", action="store_true")
    parser.add_argument("--resolve-signal-ipv4", action="store_true",
                        help="Use the published WSS endpoint's IPv4 in both certificate URL and Server IP; verify its certificate fingerprint before trusting.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = configuration(json.loads(args.ports_json.read_text()), args.resolve_media_ipv4,
                               args.resolve_signal_ipv4)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Connection configuration failed: {error}\n")
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")
